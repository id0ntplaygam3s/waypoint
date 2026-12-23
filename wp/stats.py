"""Online learner: EWMA of decode speed, prefill speed, cold-load time and
output lengths, learned from real traffic. Persisted to SQLite so learning
survives restarts.

All updates are O(1). EWMA alpha is configurable; default 0.2 means ~5 samples
to mostly forget an old regime (a machine that was swapped/rebooted).
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field


@dataclass
class BackendStats:
    decode_tps: float = 0.0        # EWMA tokens/sec generation (ALL generated
                                   # tokens, reasoning included)
    prefill_tps: float = 0.0       # EWMA tokens/sec prompt processing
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

# Sanity range for the token-ratio hint (engine-reported prompt_tokens /
# chars/4 estimate). Real tokenizers run ~0.8-3x chars/4 on prose and up
# to ~5x on dense JSON; outside the range the usage report is junk (or a
# mislabeled request) and the hint is ignored - the per-metric counter
# keeps the first-observation slot free.
MIN_TOKEN_RATIO = 0.25
MAX_TOKEN_RATIO = 8.0


class Learner:
    def __init__(self, db_path: str, alpha: float = 0.2):
        self.alpha = alpha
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
                            "kill_streak INTEGER DEFAULT 0)")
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
            self.db.execute("COMMIT")
        except BaseException:
            try:
                self.db.execute("ROLLBACK")
            except Exception:   # noqa: BLE001 - no transaction to roll back
                pass
            raise
        self.db.isolation_level = ""
        self._cache: dict[str, BackendStats] = {}
        # column order MUST match BackendStats field order (dataclass is positional)
        for row in self.db.execute("SELECT backend_id, decode_tps, prefill_tps, cold_load_s, "
                                   "out_mean, out_var, n, last_seen, total_requests, "
                                   "total_tokens_out, n_cold_obs, gen_mean, "
                                   "n_decode_obs, n_prefill_obs, n_len_obs, "
                                   "token_ratio, n_ratio_obs, kill_streak FROM stats"):
            # NULL columns (hand-edited rows, partially migrated files) become
            # the dataclass defaults - not None. A single None left in the
            # stats crashes every later EWMA with TypeError and takes each
            # proxied request down with it.
            self._cache[row[0]] = BackendStats(*(0 if v is None else v
                                                 for v in row[1:]))

    def get(self, backend_id: str) -> BackendStats:
        return self._cache.setdefault(backend_id, BackendStats())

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
                       prompt_ratio: float | None = None) -> None:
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
                    st.prefill_tps = self._ewma(st.prefill_tps, rate,
                                                st.n_prefill_obs, seed_prefill_tps)
                    st.n_prefill_obs += 1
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
        if length_ok and (vis > 0 or output_tokens > 0):
            st.n_len_obs += 1
        self._persist(backend_id)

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
        self._persist(backend_id)

    def record_load(self, backend_id: str, load_s: float,
                    seed_cold_load_s: float = 0.0) -> None:
        st = self.get(backend_id)
        st.cold_load_s = self._ewma(st.cold_load_s, load_s,
                                    st.n_cold_obs, seed_cold_load_s)
        st.n_cold_obs += 1
        self._persist(backend_id)

    def reset(self, backend_id: str) -> bool:
        """Forget everything learned about one backend (cache + DB row).
        Config seeds take over again: the next observation sets estimates
        outright (blending with the seed as prior), so re-learning starts
        clean. Returns True if there was anything to forget."""
        had = self._cache.pop(backend_id, None) is not None
        cur = self.db.execute("DELETE FROM stats WHERE backend_id = ?",
                              (backend_id,))
        self.db.commit()
        return had or cur.rowcount > 0

    def reset_all(self) -> int:
        """Forget everything learned about every backend; rows removed."""
        self._cache.clear()
        cur = self.db.execute("DELETE FROM stats")
        self.db.commit()
        return cur.rowcount

    def _persist(self, backend_id: str) -> None:
        st = self.get(backend_id)
        self.db.execute(
            "INSERT OR REPLACE INTO stats VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (backend_id, st.decode_tps, st.prefill_tps, st.cold_load_s,
             st.out_tokens_mean, st.out_tokens_var, st.n_samples,
             st.total_requests, st.total_tokens_out, st.last_seen,
             st.n_cold_obs, st.gen_tokens_mean, st.n_decode_obs,
             st.n_prefill_obs, st.n_len_obs, st.token_ratio,
             st.n_ratio_obs, st.kill_streak))
        self.db.commit()

    def snapshot(self) -> dict[str, dict]:
        return {bid: {"decode_tps": round(s.decode_tps, 1),
                      "prefill_tps": round(s.prefill_tps, 1),
                      "cold_load_s": round(s.cold_load_s, 1),
                      "out_tokens_mean": round(s.out_tokens_mean, 1),
                      "gen_tokens_mean": round(s.gen_tokens_mean, 1),
                      "token_ratio": round(s.token_ratio, 2),
                      "kill_streak": s.kill_streak,
                      "n_samples": s.n_samples,
                      "total_requests": s.total_requests}
                for bid, s in self._cache.items()}

    def close(self) -> None:
        self.db.close()