"""Online learner: EWMA of decode speed, prefill speed, cold-load time and
output lengths, learned from real traffic. Persisted to SQLite so learning
survives restarts.

All updates are O(1). EWMA alpha is configurable; default 0.2 means ~5 samples
to mostly forget an old regime (a machine that was swapped/rebooted).
"""
from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass, field


@dataclass
class BackendStats:
    decode_tps: float = 0.0        # EWMA tokens/sec generation (ALL generated
                                   # tokens, reasoning included)
    prefill_tps: float = 0.0       # EWMA tokens/sec prompt processing (NET
                                   # of the fixed per-request prefill floor
                                   # since 0.6.5 - the floor lives in
                                   # prefill_floor_s, appended last)
    cold_load_s: float = 0.0       # EWMA seconds to load when cold
    out_tokens_mean: float = 0.0   # EWMA predicted VISIBLE output length
                                   # (reasoning excluded - client-facing scale)
    out_tokens_var: float = 0.0    # EWMA variance (for risk-aware routing later)
    n_samples: int = 0
    last_seen: float = 0.0
    total_requests: int = 0
    total_tokens_out: int = 0      # cumulative ALL generated tokens
    n_cold_obs: int = 0            # cold-load observations (subset of samples)
    # NOTE: appended fields must stay last - BackendStats is constructed
    # positionally from the SELECT below.
    gen_tokens_mean: float = 0.0   # EWMA predicted TOTAL generated length
                                   # (reasoning included - the ETA scale:
                                   # gen_tokens_mean / decode_tps)
    n_decode_obs: int = 0          # samples that taught decode_tps (subset
                                   # of samples - same per-metric pattern as
                                   # n_cold_obs above)
    n_prefill_obs: int = 0         # samples that taught prefill_tps (subset
                                   # of samples - same per-metric pattern)
    n_len_obs: int = 0             # samples that taught the length means
                                   # (out_tokens_mean/var, gen_tokens_mean -
                                   # same per-metric pattern; gated on
                                   # MIN_LENGTH_SAMPLE_TOKENS)
    # NOTE: fields appended after this point must stay last (positional SELECT)
    token_ratio: float = 1.0       # EWMA engine-reported prompt_tokens /
                                   # chars/4 estimate (the tokenizer
                                   # correction the router prices prefill
                                   # with; 1.0 = estimates are accurate)
    n_ratio_obs: int = 0           # samples that taught token_ratio
                                   # (same per-metric pattern)
    kill_streak: int = 0           # consecutive TTFT watchdog kills with no
                                   # completion between (storm-breaker: the
                                   # 2nd consecutive kill pulls fully onto
                                   # the bound - or, with nothing learned
                                   # yet, seeds the censored bound; any
                                   # completion resets)
    # NOTE: fields appended after this point must stay last (positional SELECT)
    n_cache_obs: int = 0           # completed requests whose engine REPORTED
                                   # prompt-cache state (usage.
                                   # prompt_tokens_details.cached_tokens) -
                                   # the cache-evidence denominator. Unreported
                                   # (None) is unknown, never evidence.
    n_cache_hits: int = 0          # of the evidenced requests, confirmed hits
                                   # (cached > 0): the engine's own signal
    cache_remainder: float = 0.0   # EWMA of the uncached fraction
                                   # (prompt - cached) / prompt over evidenced
                                   # requests: 1.0 = every evidenced request
                                   # missed, ~0 = full prefix reuse. The
                                   # learned basis of the router's sticky
                                   # prefill credit (0.5.0 workstream A).
    cache_obs_at: float = 0.0      # wall-clock of the latest evidenced
                                   # request: staleness gate - evidence older
                                   # than CACHE_MAX_AGE_S must not bias the
                                   # router's credit forever
    len_window: list[float] = field(default_factory=list)
                                   # most recent above-floor TOTAL generated
                                   # lengths (reasoning included - the
                                   # gen/decode_tps scale): the robust
                                   # recency-aware basis of the output-length
                                   # prediction (0.5.0 workstream B).
                                   # Persisted as CSV, oldest first.
    # NOTE: fields appended after this point must stay last (positional SELECT)
    prefill_floor_s: float = 0.0   # EWMA seconds of FIXED per-request prefill
                                   # cost (cache lookup + scheduling + first
                                   # sample), independent of prompt size -
                                   # 0.6.5 residual attribution: prefill_tps
                                   # is learned NET of this floor and the
                                   # router re-adds it (br.prefill stays the
                                   # FULL undiscounted prefill). 0.0 = not
                                   # yet learned (legacy row / no floor-
                                   # dominated sample yet): the router prices
                                   # exactly as before 0.6.5.
    n_floor_obs: int = 0           # samples that taught prefill_floor_s
                                   # (same per-metric pattern as n_cold_obs)


# A prompt-processing rate beyond this is not a measurement: it means the
# engine answered from its prompt cache (no prefill work happened at all).
# Live-trial bug: a 1.2k-token sticky-session prompt "processed" in the 1 ms
# timing floor recorded ~1.2M tok/s and the router believed prompts were free
# forever. Such samples teach nothing and are dropped, not averaged in.
MAX_PLAUSIBLE_PREFILL_TPS = 50_000.0

# Same disease, decode side: tiny responses finish inside the 1 ms timing
# floor, so their measured rate is 1000 x token count - pure noise. One
# 1-token "ok" reply read 1000 tok/s and dragged a real 85 tok/s machine's
# EWMA to 268 in a single sample, sending the router to the wrong box.
# Below this size the sample still counts (lengths, totals, cold load) but
# teaches nothing about decode speed, so the rate EWMA skips it.
MIN_DECODE_SAMPLE_TOKENS = 16

# Same disease on the LENGTH means: Waypoint's own health probes and tiny
# client pings complete in 1-10 tokens. Averaged into out_tokens_mean /
# gen_tokens_mean they drag the predicted response length toward ~2, which
# shortens every ETA the router prices (predict_output_len reads these
# means) and makes real requests look far slower than predicted. A real
# completion is >= this many tokens; below it the sample still counts
# (n_samples, totals, rates) but teaches nothing about length.
MIN_LENGTH_SAMPLE_TOKENS = 24

# Minimum UNCACHED token count a prefill sample must carry to teach a rate.
# Storm fix 1: the rate comes from the uncached tokens only (the window
# processed prompt-cached of work), so a sample whose uncached remainder is
# tiny measures cache-lookup speed, not processing - the 0.4.1 guard that
# skipped samples at >=50% cache reuse still let 20-49% reuse inflate the
# rate up to 2x, and the live s2 cancel storm started there. Below the
# floor the sample teaches nothing (per-metric pattern: the first-
# observation slot stays free). Engines that report nothing (cached=None)
# keep the full-prompt behavior with the same floor.
#
# 0.5.0 (workstream C): floor raised 32 -> 128. The measured prefill window
# carries a fixed overhead (network, scheduling, wake residue): a sample
# whose work is small against that overhead measures overhead, not the
# engine - rate = work / (work/true_rate + overhead) is BIASED LOW, and
# biased low is not neutral: the live s2 box learned ~308 tok/s of prefill
# against an engine truth of ~470-506 because overhead-dominated tiny
# remainders (cache-hit leftovers above the old 32 floor) dragged the EWMA
# down sample after sample. At 128 uncached tokens the honest window on
# this fleet is >= ~0.25 s, where the overhead bias stays inside EWMA noise.
# Samples below the floor still count (n_samples, totals, lengths) and keep
# the first-observation slot free.
MIN_PREFILL_SAMPLE_TOKENS = 128

# 0.6.5 residual attribution: a prefill window is floor + work/rate, but the
# learner only ever saw rate = work/window - a rate contaminated by however
# much of the window was fixed cost. The fix attributes each sample to the
# one belief it can safely inform, judged by the predicted work share of
# the window (work / belief_rate, over window): below FLOOR_SHARE_THRESHOLD
# the sample is FLOOR evidence (teach prefill_floor_s, leave the rate
# alone); above WORK_SHARE_THRESHOLD it is WORK evidence (teach the rate
# net of the learned floor); in between it constrains neither parameter
# strongly enough to be safe and teaches NOTHING - teaching the rate there
# is exactly the pre-0.6.5 contamination path. 0.5 / 0.75 are the generic
# "mostly fixed cost" / "mostly work" lines - no per-setup constant, no
# fleet assumption. Both boundaries are silent: a sample exactly at either
# threshold teaches nothing.
FLOOR_SHARE_THRESHOLD = 0.5
WORK_SHARE_THRESHOLD = 0.75

# Plausibility cap on floor evidence: a residual above this is contention
# (a busy engine, an OS hiccup, a preempted batch), not fixed cost - fixed
# per-request overhead does not run seconds on this class of hardware. Such
# samples teach NOTHING (neither floor nor rate) and keep their slots free,
# the same drop-don't-average discipline as MAX_PLAUSIBLE_PREFILL_TPS.
MAX_PLAUSIBLE_FLOOR_S = 5.0

# Sanity range for the token-ratio hint (engine-reported prompt_tokens /
# chars/4 estimate). Real tokenizers run ~0.8-3x chars/4 on prose and up
# to ~5x on dense JSON; outside the range the usage report is junk (or a
# mislabeled request) and the hint is ignored - the per-metric counter
# keeps the first-observation slot free.
MIN_TOKEN_RATIO = 0.25
MAX_TOKEN_RATIO = 8.0

# Cache-evidence model (0.5.0 workstream A). The router's sticky prefill
# credit used to be a static inference (cache_hit_factor: assume ~85%
# prefix reuse on every session repeat, whatever the engine actually
# did). The engine's own report (usage.prompt_tokens_details.cached_tokens)
# is the trustworthy signal; these constants govern how fast telemetry
# may override the inference:
#   - CACHE_MIN_OBS: evidenced requests before the learned value is used
#     at all (below it: static inference stands - safe cold start);
#   - CACHE_SHRINK_K: shrinkage strength - the learned remainder carries
#     weight w = n / (n + K) against the static prior, so thin evidence
#     mostly keeps the inference and thick evidence converges to the
#     telemetry;
#   - CACHE_MAX_AGE_S: evidence older than this is stale - a box whose
#     cache reporting stopped (or whose workload regime changed) must not
#     keep its old credit forever;
#   - MIN_PREFILL_REMAINDER: the discount cap - however much reuse the
#     telemetry shows, at least this fraction of the prefill is always
#     priced (no request is ever "free").
CACHE_MIN_OBS = 5
CACHE_SHRINK_K = 8.0
CACHE_MAX_AGE_S = 6 * 3600.0
MIN_PREFILL_REMAINDER = 0.05

# Robust output-length estimator (0.5.0 workstream B). gen_tokens_mean is an
# EWMA, and EWMAs are not outlier-resistant: a handful of 2,300-token
# completions against a ~770-token median dragged the learned length (and
# every decode ETA priced with it) up ~2x, and an EWMA forgets slowly
# enough that the bias persisted for days. The replacement keeps a bounded
# window of the most recent above-floor completions and predicts its
# MEDIAN: robust to outliers by construction, recency-aware by window (a
# regime shift flushes within LEN_WINDOW_N completions - self-healing from
# traffic, no manual reset). Thin windows shrink toward the CONFIGURED
# default - never toward the EWMA, whose contamination is the thing being
# fixed - so one early outlier or one tiny first completion cannot whipsaw
# the ETA; a full window speaks for itself. Category discipline: the
# window stores TOTAL generated lengths (reasoning included) - the same
# scale as decode_tps and the ETA; the visible-only out_tokens_mean stays
# a display/client-expectation figure.
LEN_WINDOW_N = 32          # bounded ring: most recent above-floor completions
LEN_SHRINK_K = 8.0         # thin-window weight w = n/(n+K) against the default

# Depth-aware prefill pricing (fleet audit 2027-01-01). The global prefill
# EWMA mixes every prompt depth into one number, but engines do not run at
# one rate across sizes: the live fleet measured ~11.8K tok/s on shallow
# prompts against ~419-1691 tok/s on deep ones on the SAME box, and the
# router then priced deep prompts at whatever the traffic mix left in the
# global estimate. The learner keeps a per-(backend, depth-bucket) EWMA fed
# by the same samples that teach the global rate; the router reads the
# bucket matching the prompt it is about to price, shrunk toward the global
# learned-or-seed chain by the evidence weight n/(n+K) - thin evidence
# mostly keeps the global estimate, thick evidence converges to the bucket's
# own rate. The bucket key is the rate's NUMERATOR (uncached work tokens),
# so a cache-heavy sample teaches the rate at the depth it actually
# processed, never at the full prompt's. Boundaries are regime lines, not
# tuned constants.
DEPTH_SHRINK_K = 8.0


def depth_bucket(prompt_tokens: float) -> str:
    """Depth-bucket key for an engine-scale prompt token count.

    Pure function - the same key on the write side (samples feeding the
    bucket EWMA, keyed by the uncached work the engine processed) and the
    read side (the router pricing a prompt, keyed by its engine-scale
    estimate), so the two can never drift apart."""
    if prompt_tokens < 1024:
        return "<1024"
    if prompt_tokens < 8192:
        return "1024-8191"
    if prompt_tokens < 65536:
        return "8192-65535"
    return ">=65536"


def median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _parse_len_window(raw) -> list[float]:
    """CSV round-trip for the persisted length window. Junk entries (hand-
    edited DB, truncated write) are skipped, not fatal - a malformed window
    degrades to the anchor, it must not crash the learner like the None-float
    era did. Only the most recent LEN_WINDOW_N entries are kept."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        vals = [float(v) for v in raw]
    else:
        vals = []
        for part in str(raw).split(","):
            part = part.strip()
            if not part:
                continue
            try:
                vals.append(float(part))
            except ValueError:
                continue
    return vals[-LEN_WINDOW_N:]


class Learner:
    def __init__(self, db_path: str, alpha: float = 0.2):
        self.alpha = alpha
        # seed-divergence warning (fleet audit 2027-01-01): how far a
        # learned metric may drift from its config seed before the
        # gateway warns (bidirectional ratio; 0 = off). The App pushes
        # the live Settings value in at construction and on every
        # hot-reload, so this default only covers standalone use.
        self.seed_divergence_ratio: float = 3.0
        # optional EventLog the warning lands in (None = silent; tests
        # and embedded use may leave it unset)
        self.events = None
        # (backend_id, metric) -> divergence detail while latched.
        # Runtime-only like the event ring: the ratio is re-derived from
        # the next observation, and reset() forgets it with the rest.
        self._divergence: dict[tuple[str, str], dict] = {}
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        # The create+migrate block below must be all-or-nothing. SQLite DDL
        # is transactional, but Python's sqlite3 only opens implicit
        # transactions for DML - each ALTER TABLE would autocommit, and a
        # crash between an ALTER and its backfill UPDATE would leave the
        # column present-but-unbackfilled forever (the `if col not in
        # cols` guard then skips the fix and the rows keep DEFAULT 0
        # instead of the backfilled value). One explicit transaction makes
        # the whole migration atomic; afterwards the legacy implicit-DML
        # mode is restored for the rest of the class.
        self.db.isolation_level = None
        try:
            self.db.execute("BEGIN")
            self.db.execute("CREATE TABLE IF NOT EXISTS stats ("
                            "backend_id TEXT PRIMARY KEY, "
                            "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
                            "out_mean REAL, out_var REAL, n INTEGER, "
                            "total_requests INTEGER, total_tokens_out INTEGER, "
                            "last_seen REAL, n_cold_obs INTEGER, "
                            "gen_mean REAL, n_decode_obs INTEGER, "
                            "n_prefill_obs INTEGER, "
                            "n_len_obs INTEGER DEFAULT 0, "
                            "token_ratio REAL DEFAULT 1.0, "
                            "n_ratio_obs INTEGER DEFAULT 0, "
                            "kill_streak INTEGER DEFAULT 0, "
                            "n_cache_obs INTEGER DEFAULT 0, "
                            "n_cache_hits INTEGER DEFAULT 0, "
                            "cache_remainder REAL DEFAULT 0, "
                            "cache_obs_at REAL DEFAULT 0, "
                            "len_window TEXT DEFAULT '', "
                            "prefill_floor_s REAL DEFAULT 0, "
                            "n_floor_obs INTEGER DEFAULT 0)")
            # migration: databases written before gen_mean existed keep every
            # learned value; the new column is backfilled from the visible-output
            # mean (a lower bound - total generated >= visible - so ETAs stay sane
            # until total-scale samples arrive). No sample is ever dropped.
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(stats)")}
            if "gen_mean" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN gen_mean REAL DEFAULT 0")
                self.db.execute("UPDATE stats SET gen_mean = out_mean")
            # migration: databases written before the per-metric decode counter
            # existed fed every sample into the decode EWMA, so their EWMA
            # position is the full sample count - except rows that never learned
            # a rate (decode_tps still 0, e.g. all-sub-floor traffic), which
            # start from scratch so the first real sample is treated as first.
            if "n_decode_obs" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "n_decode_obs INTEGER DEFAULT 0")
                self.db.execute("UPDATE stats SET n_decode_obs = "
                                "CASE WHEN decode_tps > 0 THEN n ELSE 0 END")
            # migration: same per-metric treatment for the prefill EWMA - rows
            # that learned a prefill rate sit at their sample-count position;
            # rows that never learned one (prefill_tps still 0, e.g. all-tiny
            # prompts) start from scratch so the first real sample blends with
            # the seed instead of diluting against 0.
            if "n_prefill_obs" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "n_prefill_obs INTEGER DEFAULT 0")
                self.db.execute("UPDATE stats SET n_prefill_obs = "
                                "CASE WHEN prefill_tps > 0 THEN n ELSE 0 END")
            # migration: same per-metric treatment for the length means. Rows
            # that never learned a length (both means still 0 - e.g. only
            # sub-floor traffic) start from scratch; rows that did sit at
            # their sample-count position (the means absorbed every sample,
            # sub-floor ones included - history cannot be reconstructed, but
            # the position is closer to truth than 0).
            if "n_len_obs" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "n_len_obs INTEGER DEFAULT 0")
                self.db.execute("UPDATE stats SET n_len_obs = "
                                "CASE WHEN out_mean > 0 OR gen_mean > 0 "
                                "THEN n ELSE 0 END")
            # migration: storm-fix columns. token_ratio defaults to 1.0
            # (neutral: estimates assumed accurate until real usage reports
            # teach otherwise - a legacy DB's learned prefill_tps keeps its
            # meaning), the counters/streak to 0. ALTER ADD COLUMN with a
            # DEFAULT backfills existing rows, no UPDATE needed.
            if "token_ratio" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "token_ratio REAL DEFAULT 1.0")
            if "n_ratio_obs" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "n_ratio_obs INTEGER DEFAULT 0")
            if "kill_streak" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "kill_streak INTEGER DEFAULT 0")
            # migration: 0.5.0 cache-evidence columns (workstream A). Legacy
            # rows carry no evidence: n_cache_obs = 0 keeps the router on the
            # static stickiness inference until real engine telemetry
            # arrives, and cache_remainder = 0 is never read at that point
            # (Learner.cache_remainder gates on n_cache_obs). ALTER ADD
            # COLUMN with DEFAULT backfills existing rows; no UPDATE needed.
            if "n_cache_obs" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "n_cache_obs INTEGER DEFAULT 0")
            if "n_cache_hits" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "n_cache_hits INTEGER DEFAULT 0")
            if "cache_remainder" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "cache_remainder REAL DEFAULT 0")
            if "cache_obs_at" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "cache_obs_at REAL DEFAULT 0")
            # migration: 0.5.0 robust-length window (workstream B). Legacy
            # rows carry no window: empty keeps the prediction on its
            # cold-start chain (EWMA anchor / configured default) until real
            # completions refill it. TEXT DEFAULT '' needs no UPDATE.
            if "len_window" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "len_window TEXT DEFAULT ''")
            # migration: 0.6.5 prefill-floor columns. Legacy rows keep
            # prefill_floor_s = 0 - the router's floor term vanishes and
            # pricing is exactly the pre-0.6.5 formula - and n_floor_obs = 0,
            # so the first residual-attributed sample after the upgrade is
            # treated as first. No backfill and NO reset of the legacy rate:
            # a contaminated prefill_tps re-converges through the EWMA as
            # fresh samples arrive (the residual path attributes their
            # fixed-cost share to the floor instead of the rate), and
            # throwing away real history would punish every upgraded box.
            # ALTER ADD COLUMN with DEFAULT needs no UPDATE.
            if "prefill_floor_s" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "prefill_floor_s REAL DEFAULT 0")
            if "n_floor_obs" not in cols:
                self.db.execute("ALTER TABLE stats ADD COLUMN "
                                "n_floor_obs INTEGER DEFAULT 0")
            # 0.8.3: per-model cold-load priors. One scalar cold prior per
            # box prices a second model's wake with the first model's
            # learned time; this table keys the observation by (backend,
            # model) so routing prices the wake of EACH model with its own
            # evidence. Additive - existing stats rows are untouched, and
            # the scalar stays the blended fallback (dashboard + models
            # never observed per-model).
            self.db.execute("CREATE TABLE IF NOT EXISTS model_cold ("
                            "backend_id TEXT, model TEXT, "
                            "cold_load_s REAL, n_cold_obs INTEGER, "
                            "PRIMARY KEY (backend_id, model))")
            # Depth-aware prefill EWMAs (fleet audit 2027-01-01): one rate
            # per (backend, prompt-depth bucket). Same precedent as
            # model_cold: a separate table => zero churn on the positional
            # stats INSERT/SELECT. Additive - existing stats rows untouched.
            self.db.execute("CREATE TABLE IF NOT EXISTS prefill_depth ("
                            "backend_id TEXT, bucket TEXT, "
                            "tps_ewma REAL, n_obs INTEGER, updated_at REAL, "
                            "PRIMARY KEY (backend_id, bucket))")
            self.db.execute("COMMIT")
        except BaseException:
            try:
                self.db.execute("ROLLBACK")
            except Exception:   # noqa: BLE001 - no transaction to roll back
                pass
            raise
        self.db.isolation_level = ""
        self._cache: dict[str, BackendStats] = {}
        # per-model cold priors (0.8.3): (backend_id, model) -> (seconds, n)
        self._model_cold: dict[tuple[str, str], tuple[float, int]] = {}
        # depth-bucket prefill EWMAs (fleet audit 2027-01-01):
        # (backend_id, bucket) -> (tps, n_obs)
        self._prefill_depth: dict[tuple[str, str], tuple[float, int]] = {}
        # column order MUST match BackendStats field order (dataclass is positional)
        for row in self.db.execute("SELECT backend_id, decode_tps, prefill_tps, cold_load_s, "
                                   "out_mean, out_var, n, last_seen, total_requests, "
                                   "total_tokens_out, n_cold_obs, gen_mean, "
                                   "n_decode_obs, n_prefill_obs, n_len_obs, "
                                   "token_ratio, n_ratio_obs, kill_streak, "
                                   "n_cache_obs, n_cache_hits, cache_remainder, "
                                   "cache_obs_at, len_window, prefill_floor_s, "
                                   "n_floor_obs FROM stats"):
            # NULL columns (hand-edited rows, partially migrated files) become
            # the dataclass defaults - not None. A single None left in the
            # stats crashes every later EWMA with TypeError and takes each
            # proxied request down with it. The trailing len_window is TEXT:
            # parsed separately (None/'' -> empty window, junk entries
            # skipped), never coerced through the 0 trick. The two 0.6.5
            # columns trail it and get the same NULL->default coercion.
            st = BackendStats(*(0 if v is None else v for v in row[1:-3]))
            st.len_window = _parse_len_window(row[-3])
            st.prefill_floor_s = 0.0 if row[-2] is None else row[-2]
            st.n_floor_obs = 0 if row[-1] is None else row[-1]
            self._cache[row[0]] = st
        for bid, model, cold_s, n in self.db.execute(
                "SELECT backend_id, model, cold_load_s, n_cold_obs "
                "FROM model_cold"):
            self._model_cold[(bid, model)] = (
                0.0 if cold_s is None else cold_s,
                0 if n is None else n)
        for bid, bucket, tps, n in self.db.execute(
                "SELECT backend_id, bucket, tps_ewma, n_obs "
                "FROM prefill_depth"):
            # Corrupt-door policy (tests/test_stats_corrupt_state.py): the
            # writer only ever stores positive finite rates (uncached work
            # >= the sample minimum over prefill_s > 0), so a NULL,
            # non-positive or non-finite row is hand-edited or corrupted
            # state, not evidence - drop it instead of pricing from it.
            # The next healthy observation rewrites the row (INSERT OR
            # REPLACE), so a dropped row self-heals.
            if tps is None or not math.isfinite(tps) or tps <= 0:
                continue
            self._prefill_depth[(bid, bucket)] = (tps, 0 if n is None else n)

    def get(self, backend_id: str) -> BackendStats:
        return self._cache.setdefault(backend_id, BackendStats())

    def model_cold_s(self, backend_id: str, model: str) -> float:
        """Learned cold-load seconds for `model` on this backend (0.8.3).
        0.0 = never observed per-model: callers fall back to the backend
        scalar (blended across models) and then the user seed."""
        if not model:
            return 0.0
        ent = self._model_cold.get((backend_id, model))
        return ent[0] if ent else 0.0

    def prefill_tps_for(self, backend_id: str, prompt_tokens: float) -> float:
        """Depth-aware prefill rate for pricing a prompt of this size
        (fleet audit 2027-01-01). 0.0 = nothing learned: callers fall back
        to the seed/default chain exactly as before.

        The bucket matching the prompt's depth carries the evidence. Thin
        bucket evidence shrinks toward the GLOBAL learned rate by
        w = n/(n+K) (K = DEPTH_SHRINK_K) - the same shrinkage shape the
        cache-remainder and length predictors use: a couple of samples at
        one depth mostly keep the global estimate (which every depth's
        samples feed), thick evidence converges to the bucket's own rate.
        An UNSEEN bucket is the global rate outright - a depth never
        observed must not invent a correction.

        Unit consistency: buckets are keyed by engine-scale token counts
        (the write side keys by the uncached work the engine processed),
        so callers pass engine-scale counts - the router scales its
        chars/4 estimate by the learned token_ratio first, exactly as the
        work term it prices does."""
        st = self._cache.get(backend_id)
        # Corrupt door: a hand-edited stats row can carry a non-positive or
        # non-finite global rate; 0.0 sends the caller down the seed/default
        # chain exactly like "nothing learned" (the writer can only store
        # positive finite rates - same policy as the prefill_depth loader).
        if (st is None or not math.isfinite(st.prefill_tps)
                or st.prefill_tps <= 0):
            return 0.0
        ent = self._prefill_depth.get((backend_id, depth_bucket(prompt_tokens)))
        if ent is None or ent[1] <= 0:
            return st.prefill_tps
        bucket_tps, n_b = ent
        # same door on the bucket side: the loader drops corrupt rows, and
        # this gate also covers a map poked at runtime
        if not math.isfinite(bucket_tps) or bucket_tps <= 0:
            return st.prefill_tps
        w = n_b / (n_b + DEPTH_SHRINK_K)
        return w * bucket_tps + (1.0 - w) * st.prefill_tps

    def record_model_cold(self, backend_id: str, model: str, load_s: float,
                          seed_cold_load_s: float = 0.0) -> None:
        """Attribute one wake observation to (backend, model). Same EWMA
        semantics as the backend scalar: the first sample sets the estimate
        (seed-blended), later samples decay toward it."""
        if not model or load_s <= 0:
            return
        key = (backend_id, model)
        old, n = self._model_cold.get(key, (0.0, 0))
        val = self._ewma(old, load_s, n, seed_cold_load_s)
        self._model_cold[key] = (val, n + 1)
        self.db.execute("INSERT OR REPLACE INTO model_cold "
                        "VALUES (?, ?, ?, ?)", (backend_id, model, val, n + 1))
        self.db.commit()

    def _ewma(self, old: float, new: float, n_prior: int, seed: float = 0.0) -> float:
        """n_prior = number of samples seen BEFORE this one. The first sample
        must set the estimate outright (no dilution from the 0 default) - but a
        seed, when supplied, counts as a prior pseudo-sample: the observation
        moves the estimate by alpha away from the seed, so a single outlier
        cannot throw away human knowledge (live-trial bug: one 16.6 s request
        replaced s1's 85 tok/s seed with 3.9 tok/s and routing avoided s1
        forever, which then prevented any recovery sample)."""
        if n_prior == 0:
            if seed > 0:
                return (1 - self.alpha) * seed + self.alpha * new
            return new
        return (1 - self.alpha) * old + self.alpha * new

    def record_request(self, backend_id: str, prompt_tokens: int, output_tokens: int,
                       prefill_s: float, decode_s: float, cold_load_s: float | None = None,
                       seed_decode_tps: float = 0.0, seed_prefill_tps: float = 0.0,
                       seed_cold_load_s: float = 0.0,
                       visible_tokens: int | None = None,
                       cached_tokens: int | None = None,
                       prompt_ratio: float | None = None,
                       cold_model: str = "") -> None:
        """Record a completed request. cold_load_s=None means the model was already loaded.
        seed_* are the config priors for this backend (0 = no prior).

        output_tokens is ALL generated tokens (reasoning included) measured
        over the generation window; visible_tokens is the client-visible part
        (None = unknown, assumed equal to the total - text-only backends).
        The split keeps thinking-model traffic from corrupting the learner:
        decode_tps counts every generated token (reasoning time is generation,
        not prefill), out_tokens_mean stays on the visible scale, and
        gen_tokens_mean - the ETA scale - tracks the total.

        cached_tokens is the engine-reported prompt-cache hit (usage.
        prompt_tokens_details.cached_tokens; None when unreported). The
        prefill rate comes from the UNCACHED tokens only - the window
        processed prompt-cached of work, so the full-prompt rate overstates
        the engine by up to the reuse factor (the s2 cancel storm). A tiny
        uncached remainder measures cache-lookup speed and teaches nothing.
        Since 0.6.5 the window also carries a FIXED per-request floor: a
        sample whose window is mostly floor teaches prefill_floor_s instead
        of dragging the rate down (_attribute_prefill).

        prompt_ratio is the proxy-computed tokenizer correction (engine-
        reported prompt_tokens / chars/4 estimate; None when unreported or
        the estimate was too small to be meaningful). Out-of-range values
        are ignored."""
        st = self.get(backend_id)
        st.n_samples += 1
        st.total_requests += 1
        st.total_tokens_out += output_tokens
        st.last_seen = time.time()
        st.kill_streak = 0          # a completion proves the machine healthy:
                                    # the storm-breaker backs off until then
        vis = output_tokens if visible_tokens is None else max(visible_tokens, 0)
        if prefill_s > 0 and prompt_tokens > 0:
            work = (prompt_tokens if cached_tokens is None
                    else max(prompt_tokens - cached_tokens, 0))
            if work >= MIN_PREFILL_SAMPLE_TOKENS:
                rate = work / prefill_s
                if rate <= MAX_PLAUSIBLE_PREFILL_TPS:
                    # per-metric counter (like n_decode_obs): gated samples
                    # (cache hits inside the timing floor measure
                    # >50_000 tok/s, tiny uncached remainders measure
                    # cache-lookup speed - both teach nothing) must NOT
                    # consume the "first observation" slot - keyed off
                    # n_samples they made the next real sample dilute
                    # against the 0 default and skip the seed prior: a
                    # seeded box read 6x slower on prefill and the router
                    # avoided it.
                    if st.n_prefill_obs == 0 or st.prefill_tps <= 0:
                        # FIRST observation: face value, seed-blended
                        # exactly as before 0.6.5. Residual attribution
                        # needs a rate to attribute against and the first
                        # sample has none - the legacy behavior IS the
                        # cold-start behavior (the <=0 guard also covers a
                        # hand-edited row with a spent counter and no rate).
                        st.prefill_tps = self._ewma(st.prefill_tps, rate,
                                                    st.n_prefill_obs, seed_prefill_tps)
                        st.n_prefill_obs += 1
                        # the depth bucket follows the global rate: the
                        # same sample teaches both (fleet audit
                        # 2027-01-01). The bucket has no per-depth seed,
                        # so its first sample is face value - the read
                        # side's shrinkage keeps thin buckets near the
                        # global estimate anyway.
                        self._feed_prefill_depth(backend_id, work, rate)
                    else:
                        # 0.6.5: the window is floor + work/rate - teach the
                        # floor and the rate from their own shares instead of
                        # charging the whole window to the rate.
                        taught = self._attribute_prefill(st, work, prefill_s)
                        if taught is not None:
                            # bucket fed ONLY when the sample actually taught
                            # a rate: floor evidence and ambiguous windows
                            # say nothing about the rate at this depth - the
                            # same rule the global rate follows.
                            self._feed_prefill_depth(backend_id, work, taught)
        # Cache-evidence tracking (0.5.0 workstream A): the engine's own
        # report is the only trustworthy cache signal - stickiness is an
        # inference. Every COMPLETED evidenced request updates the
        # uncached-fraction EWMA: a miss (cached=0) is real evidence of
        # remainder 1.0, a hit pulls it toward the observed reuse, and
        # UNKNOWN (cached=None) updates NOTHING - unknown is not a hit.
        # Pure prompt-side accounting: no reasoning tokens, no decode
        # duration, no wall-clock timing enters the ratio. Cancelled,
        # failed and malformed requests never reach here (the proxy only
        # records completed, well-formed bodies).
        if cached_tokens is not None and prompt_tokens > 0:
            cached = min(max(cached_tokens, 0), prompt_tokens)   # engine quirk:
            st.cache_remainder = self._ewma(                     # cached may
                st.cache_remainder,                              # exceed the
                (prompt_tokens - cached) / prompt_tokens,        # reported
                st.n_cache_obs)                                  # prompt
            st.n_cache_obs += 1
            if cached > 0:
                st.n_cache_hits += 1
            st.cache_obs_at = time.time()
        if prompt_ratio is not None and MIN_TOKEN_RATIO <= prompt_ratio <= MAX_TOKEN_RATIO:
            # per-metric counter: out-of-range junk keeps the slot free
            st.token_ratio = self._ewma(st.token_ratio, prompt_ratio,
                                        st.n_ratio_obs)
            st.n_ratio_obs += 1
        if decode_s > 0 and output_tokens >= MIN_DECODE_SAMPLE_TOKENS:
            # per-metric counter (like n_cold_obs): a sub-floor sample must
            # NOT consume the "first observation" slot. Gated samples still
            # advance n_samples, so keying the EWMA off it would make the
            # next real sample look like a later one: it would dilute against
            # the 0 default and skip the seed prior, silently trusting a
            # fresh box at a fraction of its real speed.
            st.decode_tps = self._ewma(st.decode_tps, output_tokens / decode_s,
                                       st.n_decode_obs, seed_decode_tps)
            st.n_decode_obs += 1
        if cold_load_s is not None and cold_load_s > 0:
            # per-metric counter: early warm requests must not dilute the
            # first cold-load observation
            st.cold_load_s = self._ewma(st.cold_load_s, cold_load_s,
                                        st.n_cold_obs, seed_cold_load_s)
            st.n_cold_obs += 1
            if cold_model:
                # (0.8.3) ALSO attribute the wake to the per-model prior:
                # the scalar stays the blended fallback (dashboard, models
                # never observed per-model), the per-model table is what
                # routing prices the next wake of THIS model with.
                self.record_model_cold(backend_id, cold_model, cold_load_s,
                                       seed_cold_load_s)
        # Length means are gated like the decode rate: probe-sized completions
        # (1-10 tokens) would drag the predicted length - and with it every
        # ETA - toward noise. The per-metric counter keeps the "first
        # observation" slot free for the first REAL completion, exactly the
        # n_decode_obs pattern above.
        length_ok = output_tokens >= MIN_LENGTH_SAMPLE_TOKENS
        if length_ok and vis > 0:
            delta = vis - st.out_tokens_mean
            st.out_tokens_mean = self._ewma(st.out_tokens_mean, vis, st.n_len_obs)
            st.out_tokens_var = self._ewma(st.out_tokens_var, delta * delta,
                                           st.n_len_obs)
        if length_ok and output_tokens > 0:
            st.gen_tokens_mean = self._ewma(st.gen_tokens_mean, output_tokens,
                                            st.n_len_obs)
            # Robust window (0.5.0 workstream B): the SAME above-floor gate
            # feeds the recency-aware median predictor. The ring cap evicts
            # the oldest sample, so a regime shift flushes within
            # LEN_WINDOW_N completions - no manual reset, ever.
            st.len_window.append(float(output_tokens))
            if len(st.len_window) > LEN_WINDOW_N:
                del st.len_window[:len(st.len_window) - LEN_WINDOW_N]
        if length_ok and (vis > 0 or output_tokens > 0):
            st.n_len_obs += 1
        # seed-divergence watch (fleet audit 2027-01-01): compare the
        # learned global estimates against the seeds THIS call carried -
        # an operator who re-seeds a backend (an audit case: 2000 ->
        # 9420 while the learned ring still held the old regime) sees the
        # mismatch on the very next request, not after the EWMA drifts
        # there. Idempotent: latched episodes update, never re-warn.
        self._check_divergence(backend_id, "prefill_tps",
                               st.prefill_tps, seed_prefill_tps)
        self._check_divergence(backend_id, "cold_load_s",
                               st.cold_load_s, seed_cold_load_s)
        self._persist(backend_id)

    def _attribute_prefill(self, st: BackendStats, work: int,
                           prefill_s: float) -> float | None:
        """0.6.5 residual attribution: split the prefill window into the
        fixed floor and the work it carried, instead of charging the whole
        window to the rate.

        Returns the rate the sample taught, or None when it taught only the
        floor (or nothing): the depth-bucket EWMA follows the same rule
        (fleet audit 2027-01-01) - a sample that does not teach the global
        rate does not teach any bucket rate either.

        The window is floor + work/true_rate, but the old learner taught
        rate = work/window - contaminated by however much of the window was
        fixed cost. The smaller the uncached work (exactly when the cache
        hit rate is high - the product's target workload), the more
        floor-dominated the sample and the lower the taught rate: the live
        fleet's learned rate drifted 2637 -> 9599 tok/s across a day of
        prod traffic while the engine never changed - the rate tracked the
        traffic MIX, not the machine, and the router then priced every full
        prompt at the drifted rate.

        Attribute instead of teaching blindly. Predicted work time under
        the current rate belief is work_s = work / rate; the sample's work
        share s = work_s / window decides which belief it can inform:
          - s < FLOOR_SHARE_THRESHOLD: the window is mostly NOT work ->
            FLOOR evidence: teach prefill_floor_s with the unexplained
            time (window - work_s) and leave the rate ALONE (a tiny rate
            from this sample would drag the EWMA toward the sticky-traffic
            illusion). A residual above MAX_PLAUSIBLE_FLOOR_S is
            contention, not fixed cost: dropped, slots free
            (drop-don't-average discipline).
          - s > WORK_SHARE_THRESHOLD: work explains most of the window ->
            WORK evidence: teach the rate net of the learned floor,
            work / (window - floor). Once the floor is learned this is
            floor-insensitive; replay-verified, mixed traffic (sticky +
            fresh) converges to the true (floor, rate) pair from any
            starting point. The learned floor doubles as a cache-lie
            filter: a window shorter than the floor cannot contain the
            claimed work (net_s <= 0 -> silence).
          - in between: the sample constrains neither parameter strongly
            enough -> teach NOTHING.
        With floor 0 and a work-dominated sample the formula reduces to
        work/window - the pre-0.6.5 behavior - so pure regimes degrade
        gracefully to the old fixed point instead of diverging.
        """
        work_s = work / st.prefill_tps
        share = work_s / prefill_s
        if share < FLOOR_SHARE_THRESHOLD:
            residual = prefill_s - work_s
            if residual <= MAX_PLAUSIBLE_FLOOR_S:
                st.prefill_floor_s = self._ewma(st.prefill_floor_s, residual,
                                                st.n_floor_obs)
                st.n_floor_obs += 1
            # else: contention-sized residual - teaches nothing, slots free
            return None                   # floor evidence: rate untouched
        if share <= WORK_SHARE_THRESHOLD:
            return None                   # ambiguous band: teach nothing
        net_s = prefill_s - st.prefill_floor_s
        if net_s <= 0:
            # the learned floor alone exceeds the whole window:
            # contradictory evidence (the floor cannot be that large if
            # this window also carried work - or the engine lied about a
            # cache hit). Teach nothing rather than a spike.
            return None
        rate = work / net_s
        if rate > MAX_PLAUSIBLE_PREFILL_TPS:
            return None                   # implausible: dropped, slots free
        st.prefill_tps = self._ewma(st.prefill_tps, rate, st.n_prefill_obs)
        st.n_prefill_obs += 1
        return rate

    def record_overrun(self, backend_id: str, prompt_tokens: int,
                       window_s: float) -> None:
        """Teach from a watchdog kill: the TTFT deadline passed with no first
        token, so this backend is BOUNDED FROM ABOVE on prefill speed.

        The request did not process `prompt_tokens` within `window_s`, so its
        true uncached rate is at most prompt_tokens / window_s - and that
        bound is itself conservative (the window includes the grace slack and
        possibly a load wait, and the engine may have been seconds from done).
        Two guards keep the correction safe:
          - pull DOWN only, and only toward the bound: an estimate already
            below it is left alone (a kill says nothing about a machine the
            router already believes is slow);
          - the proxy only calls this for warm dispatches (an idle backend's
            kill conflates cold load with prefill) - see wp/proxy.py.
        Storm-breaker escalation: the FIRST kill is a gentle alpha step, but
        a consecutive kill with no completion between pulls FULLY onto the
        bound - the live cancel storm re-dispatched the same rid onto an
        over-fast estimate and every retry died the same way; repeated
        gentle steps could not outrun it. ANY completed request resets the
        streak (record_request), so a healthy machine is never punished
        twice for one bad window.

        Censored seeding (storm hardening): a backend with NO learned rate
        is priced off the config seed, so the old "bound never seeds" guard
        made kills powerless exactly where they were needed - prefill_tps
        == 0 failed the pull-down gate, retries reused the same too-short
        window, and only a manual stats reset broke the loop (the live
        0.4.1 storm). At the escalation point (2nd consecutive kill) the
        bound now SEEDS the unlearned estimate: a censored measurement
        beats an unused prior that real traffic has just contradicted
        twice. The seed spends the first-observation slot (n_prefill_obs =
        1) so the next real completion blends toward the measurement
        instead of back toward the falsified seed. A SINGLE kill still
        never seeds - weak evidence, one kill can be a transient
        contention episode.

        prompt_tokens is the chars/4 estimate (the engine never answered, so
        its real count is unknowable); the learned token_ratio scales the
        bound into engine-token units like every other correction."""
        if prompt_tokens <= 0 or window_s <= 0:
            return
        st = self.get(backend_id)
        st.kill_streak += 1
        ratio = st.token_ratio if st.token_ratio > 0 else 1.0
        bound = prompt_tokens * ratio / window_s
        if st.prefill_tps > 0:
            if bound < st.prefill_tps:
                if st.kill_streak >= 2:
                    st.prefill_tps = max(bound, 1.0)
                else:
                    st.prefill_tps = max((1 - self.alpha) * st.prefill_tps
                                         + self.alpha * bound, 1.0)
        elif st.kill_streak >= 2:
            # Censored seeding (storm hardening): nothing learned yet, so
            # the router prices this box off the config seed - and two
            # consecutive kills have just contradicted that seed with real
            # traffic. The old guard left kills powerless here (the pull
            # gate needs prefill_tps > 0): retries reused the same too-short
            # window and only a manual stats reset broke the loop. The
            # bound is a censored MEASUREMENT and strictly more honest than
            # the unused prior - seed with it, at the escalation point only
            # (a single kill is weak evidence). Spending the first-
            # observation slot keeps the falsified seed from re-entering on
            # the next completion (n_prefill_obs == 0 would blend with it).
            st.prefill_tps = max(bound, 1.0)
            st.n_prefill_obs = 1
        # The depth bucket follows the kill too (fleet audit 2027-01-01):
        # the bound caps the rate at THIS prompt depth from above. Same
        # censored semantics as the global update, keyed in engine-scale
        # tokens (the bound's own numerator) so bucket boundaries mean the
        # same thing on both sides.
        self._feed_depth_bound(st, backend_id,
                               int(prompt_tokens * ratio), bound)
        self._persist(backend_id)

    def _feed_prefill_depth(self, backend_id: str, work_tokens: int,
                            rate: float) -> None:
        """Feed one observed rate sample into the (backend, depth-bucket)
        EWMA (fleet audit 2027-01-01). Same EWMA semantics as every other
        rate, minus the seed: no seed exists per depth, so the first
        sample at a bucket is face value and later samples decay toward
        it. Keyed by the engine-scale uncached work the sample actually
        processed - the rate's numerator - so a cache-heavy sample teaches
        the rate at the depth it ran, never at the full prompt's. Persisted
        by the caller's _persist commit (one commit per record call)."""
        bucket = depth_bucket(work_tokens)
        key = (backend_id, bucket)
        old, n = self._prefill_depth.get(key, (0.0, 0))
        val = self._ewma(old, rate, n)
        self._prefill_depth[key] = (val, n + 1)
        self.db.execute("INSERT OR REPLACE INTO prefill_depth "
                        "VALUES (?, ?, ?, ?, ?)",
                        (backend_id, bucket, val, n + 1, time.time()))

    def _feed_depth_bound(self, st: BackendStats, backend_id: str,
                          work_tokens: int, bound: float) -> None:
        """Fold a watchdog-kill bound into the bucket EWMA (fleet audit
        2027-01-01). A kill bounds prefill speed at this prompt depth from
        ABOVE - mirror the global censored rules: pull DOWN only, and only
        toward the bound (an estimate already below it is consistent with
        the kill and left alone), gentle alpha step on the first kill,
        full pull onto the bound at the escalation point. An UNSEEN bucket
        is left unseen: seeding a bucket from a censored sample would
        invent depth evidence from one kill, and the read side already
        falls back to the global rate - which is where the global path's
        own escalation prices unlearned boxes."""
        key = (backend_id, depth_bucket(work_tokens))
        ent = self._prefill_depth.get(key)
        if ent is None:
            return
        old, n = ent
        if bound >= old:
            return                        # already below the bound: silent
        if st.kill_streak >= 2:
            val = max(bound, 1.0)
        else:
            val = max((1 - self.alpha) * old + self.alpha * bound, 1.0)
        self._prefill_depth[key] = (val, n + 1)
        self.db.execute("INSERT OR REPLACE INTO prefill_depth "
                        "VALUES (?, ?, ?, ?, ?)",
                        (backend_id, key[1], val, n + 1, time.time()))

    def _check_divergence(self, backend_id: str, metric: str,
                          learned: float, seed: float) -> None:
        """Edge-triggered seed-divergence latch (fleet audit 2027-01-01).

        A learned metric that has drifted more than `seed_divergence_ratio`
        x away from its config seed - in EITHER direction (the learned rate
        far below the seed means the seed over-prices the box; far above
        means it under-prices it) - warns exactly ONCE per episode: the
        event fires on the crossing, the latch holds while the divergence
        persists (updating its detail for the dashboard), and re-arms only
        once the ratio drops back below the threshold. No flapping inside
        one regime, no event spam while an operator works the problem.

        Nothing to compare = nothing to warn about: a zero seed (never
        seeded) or a zero learned value (nothing observed yet) skips the
        check and re-arms any stale latch. A non-finite learned value
        (corrupt persisted state - inf survives SQLite, unlike NaN)
        skips the same way: warning at ratio inf is noise, not signal."""
        key = (backend_id, metric)
        ratio = self.seed_divergence_ratio
        if (ratio > 0 and math.isfinite(learned) and learned > 0
                and math.isfinite(seed) and seed > 0):
            r = max(learned, seed) / min(learned, seed)
            if r > ratio:
                ent = self._divergence.get(key)
                if ent is None:
                    self._divergence[key] = {"metric": metric,
                                             "learned": learned,
                                             "seed": seed, "ratio": r}
                    self._emit_divergence(backend_id, metric,
                                          learned, seed, r)
                else:
                    # already latched: keep the detail current for the
                    # dashboard, but never re-warn
                    ent.update(learned=learned, seed=seed, ratio=r)
                return
        self._divergence.pop(key, None)   # back under the threshold: re-arm

    def _emit_divergence(self, backend_id: str, metric: str,
                         learned: float, seed: float, ratio: float) -> None:
        """One secret-free event-ring row per divergence episode. The
        numbers are rates and durations - never keys, hosts or prompts."""
        if self.events is None:
            return
        if metric == "prefill_tps":
            label, unit = "prefill rate", "tok/s"
        else:
            label, unit = "cold load", "s"
        self.events.add(
            "stats",
            f"seed divergence: {label} learned {learned:.1f} {unit} vs "
            f"seed {seed:.1f} {unit} ({ratio:.1f}x)",
            backend=backend_id)

    def reseed(self, backend_id: str, seed_prefill_tps: float,
               seed_cold_load_s: float) -> None:
        """Re-evaluate the divergence latches against new seed values.

        The latch is edge-triggered on observations (record_request /
        record_load), but seeds also change on paths that generate no
        observations at all - an admin PATCH, a bench seed write, a hot
        config reload - and a DISABLED backend never generates any, so a
        latch fired against a stale seed would otherwise persist on the
        dashboard forever after the operator corrected it (fleet audit
        follow-up: a stale cold-load tag survived a manual seed fix on a
        disabled box for exactly this reason). Re-runs the check against
        the current learned estimates: a corrected seed under the
        threshold pops the latch (re-arms), a still-diverged seed updates
        the detail without re-warning, and a zero or non-finite seed
        re-arms exactly like the observation path. An unknown backend is
        a no-op: no learned state means nothing can diverge, and a latch
        cannot exist without state (latches are born from observations)."""
        st = self._cache.get(backend_id)
        if st is None:
            return
        self._check_divergence(backend_id, "prefill_tps",
                               st.prefill_tps, seed_prefill_tps)
        self._check_divergence(backend_id, "cold_load_s",
                               st.cold_load_s, seed_cold_load_s)

    def record_load(self, backend_id: str, load_s: float,
                    seed_cold_load_s: float = 0.0, model: str = "") -> None:
        st = self.get(backend_id)
        st.cold_load_s = self._ewma(st.cold_load_s, load_s,
                                    st.n_cold_obs, seed_cold_load_s)
        st.n_cold_obs += 1
        self._check_divergence(backend_id, "cold_load_s",
                               st.cold_load_s, seed_cold_load_s)
        if model:
            # (0.8.3) prober-timed wake the engine named: attribute per-model too
            self.record_model_cold(backend_id, model, load_s, seed_cold_load_s)
        self._persist(backend_id)

    def cache_remainder(self, backend_id: str, *, prior: float,
                        now: float | None = None) -> float | None:
        """Expected fraction of prefill work a STICKY repeat request still
        pays on this backend, from engine-reported cache evidence only.

        None = no usable evidence (never evidenced, below the confidence
        threshold, or stale): the caller keeps its static stickiness
        inference. Otherwise the learned uncached-fraction EWMA shrunk
        toward `prior` (the static inference) by the evidence weight
        w = n / (n + CACHE_SHRINK_K) - thin evidence mostly keeps the
        inference, thick evidence converges to the telemetry - and floored
        at MIN_PREFILL_REMAINDER so no amount of observed reuse credits
        the prefill away entirely. Stale evidence (older than
        CACHE_MAX_AGE_S, or never timestamped) is dropped: last week's
        cache behaviour must not bias credit forever."""
        st = self._cache.get(backend_id)
        if st is None or st.n_cache_obs < CACHE_MIN_OBS:
            return None
        now = time.time() if now is None else now
        if st.cache_obs_at <= 0.0 or now - st.cache_obs_at > CACHE_MAX_AGE_S:
            return None
        w = st.n_cache_obs / (st.n_cache_obs + CACHE_SHRINK_K)
        r = w * st.cache_remainder + (1.0 - w) * prior
        return max(r, MIN_PREFILL_REMAINDER)

    def gen_len_estimate(self, backend_id: str, *, fallback: float) -> float:
        """Predicted TOTAL generated length (reasoning included - the
        decode_tps/ETA scale) for this backend: the MEDIAN of the recent
        above-floor window.

        Why not the EWMA mean: EWMAs are not outlier-resistant - a handful
        of 2,300-token completions against a ~770-token median dragged the
        learned length (and every decode ETA) up ~2x for days. A median of
        the bounded recent window is robust by construction and recency-
        aware by window: a regime shift flushes within LEN_WINDOW_N
        completions.

        Shrinkage (thin windows only, n < LEN_WINDOW_N): the median of a
        few samples is noisy, so it carries weight w = n/(n+LEN_SHRINK_K)
        against the CONFIGURED default - never against the EWMA, whose
        contamination is the very thing being fixed. A full window predicts
        its median outright.

        0.0 = nothing known at all (empty window AND no EWMA): the caller
        falls back to the configured default. An empty window WITH an
        established EWMA degrades to that EWMA - an upgraded fleet keeps
        its pre-0.5.0 behaviour until fresh completions refill the window
        (migration safety), and the refill hands over gradually."""
        st = self._cache.get(backend_id)
        if st is None:
            return 0.0
        if not st.len_window:
            return st.gen_tokens_mean          # 0.0 when nothing is known
        if len(st.len_window) >= LEN_WINDOW_N:
            return median(st.len_window)       # full ring: thick evidence
        w = len(st.len_window) / (len(st.len_window) + LEN_SHRINK_K)
        return w * median(st.len_window) + (1.0 - w) * fallback

    def reset(self, backend_id: str) -> bool:
        """Forget everything learned about one backend (cache + DB row +
        per-model cold priors + depth-bucket rates + divergence latch).
        Config seeds take over again: the next observation sets estimates
        outright (blending with the seed as prior), so re-learning starts
        clean. Returns True if there was anything to forget."""
        had = self._cache.pop(backend_id, None) is not None
        for key in [k for k in self._model_cold if k[0] == backend_id]:
            del self._model_cold[key]
        for key in [k for k in self._prefill_depth if k[0] == backend_id]:
            del self._prefill_depth[key]
        for key in [k for k in self._divergence if k[0] == backend_id]:
            del self._divergence[key]
        cur = self.db.execute("DELETE FROM stats WHERE backend_id = ?",
                              (backend_id,))
        cur2 = self.db.execute("DELETE FROM model_cold WHERE backend_id = ?",
                               (backend_id,))
        cur3 = self.db.execute("DELETE FROM prefill_depth WHERE backend_id = ?",
                               (backend_id,))
        self.db.commit()
        return had or cur.rowcount > 0 or cur2.rowcount > 0 or cur3.rowcount > 0

    def reset_all(self) -> int:
        """Forget everything learned about every backend; rows removed."""
        self._cache.clear()
        self._model_cold.clear()
        self._prefill_depth.clear()
        self._divergence.clear()
        cur = self.db.execute("DELETE FROM stats")
        cur2 = self.db.execute("DELETE FROM model_cold")
        cur3 = self.db.execute("DELETE FROM prefill_depth")
        self.db.commit()
        return cur.rowcount + cur2.rowcount + cur3.rowcount

    def _persist(self, backend_id: str) -> None:
        st = self.get(backend_id)
        # placeholder count and value order MUST match the CREATE-TABLE
        # column order (positional INSERT OR REPLACE); the 0.5.0 cache
        # columns and the 0.6.5 floor columns were appended last there too.
        self.db.execute(
            "INSERT OR REPLACE INTO stats VALUES ("
            "?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (backend_id, st.decode_tps, st.prefill_tps, st.cold_load_s,
             st.out_tokens_mean, st.out_tokens_var, st.n_samples,
             st.total_requests, st.total_tokens_out, st.last_seen,
             st.n_cold_obs, st.gen_tokens_mean, st.n_decode_obs,
             st.n_prefill_obs, st.n_len_obs, st.token_ratio,
             st.n_ratio_obs, st.kill_streak,
             st.n_cache_obs, st.n_cache_hits, st.cache_remainder,
             st.cache_obs_at,
             ",".join(str(v) for v in st.len_window),
             st.prefill_floor_s, st.n_floor_obs))
        self.db.commit()

    def snapshot(self) -> dict[str, dict]:
        return {bid: {"decode_tps": round(s.decode_tps, 1),
                      "prefill_tps": round(s.prefill_tps, 1),
                      # 0.6.5: the learned fixed per-request prefill cost the
                      # rate is net of (0.0 = not yet learned; the router
                      # prices exactly as before)
                      "prefill_floor_s": round(s.prefill_floor_s, 3),
                      "cold_load_s": round(s.cold_load_s, 1),
                      "out_tokens_mean": round(s.out_tokens_mean, 1),
                      "gen_tokens_mean": round(s.gen_tokens_mean, 1),
                      "token_ratio": round(s.token_ratio, 2),
                      "kill_streak": s.kill_streak,
                      "n_samples": s.n_samples,
                      "total_requests": s.total_requests,
                      # per-metric evidence counts (0.6.0 dashboard): how
                      # many samples actually taught each rate, so the
                      # Learned-stats table can tag a value as seed (no
                      # observations yet) vs learned.
                      "n_decode_obs": s.n_decode_obs,
                      "n_prefill_obs": s.n_prefill_obs,
                      "n_cold_obs": s.n_cold_obs,
                      # cache-evidence diagnostics (0.5.0): hit probability
                      # with its evidence count (confidence), and the learned
                      # uncached fraction the router's sticky credit shrinks
                      # from. None while no engine has reported cache state.
                      "n_cache_obs": s.n_cache_obs,
                      "cache_hit_rate": (round(s.n_cache_hits / s.n_cache_obs, 2)
                                         if s.n_cache_obs else None),
                      "cache_remainder": (round(s.cache_remainder, 3)
                                          if s.n_cache_obs else None),
                      # robust length prediction (0.5.0 workstream B): the
                      # median of the recent window (None until completions
                      # refill it) and how full the window is.
                      "gen_len_median": (round(median(s.len_window), 1)
                                         if s.len_window else None),
                      "n_len_window": len(s.len_window),
                      # seed-divergence warning (fleet audit 2027-01-01):
                      # latched episodes only - metric + both values + the
                      # ratio - so the dashboard can tag the row without
                      # re-deriving anything. Empty list = all consistent.
                      "seed_divergence": [
                          {"metric": e["metric"],
                           "learned": round(e["learned"], 2),
                           "seed": round(e["seed"], 2),
                           "ratio": round(e["ratio"], 2)}
                          for m in ("prefill_tps", "cold_load_s")
                          for e in [self._divergence.get((bid, m))]
                          if e is not None]}
                for bid, s in self._cache.items()}

    def close(self) -> None:
        self.db.close()