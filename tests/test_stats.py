"""Learner (wp/stats.py): EWMA semantics, persistence, snapshot shape.

Contract:
  - first sample of a metric == the observed value (no dilution from 0),
    UNLESS a seed is supplied: the seed then acts as a prior pseudo-sample,
    so the first observation moves the estimate by alpha only
  - subsequent samples move the estimate by alpha toward the observation
  - everything survives a restart (SQLite)
"""
import sqlite3

import pytest

from wp.events import EventLog
from wp.stats import (CACHE_MAX_AGE_S, DEPTH_SHRINK_K, LEN_WINDOW_N,
                      MIN_LENGTH_SAMPLE_TOKENS, MIN_PREFILL_REMAINDER, Learner,
                      _parse_len_window, depth_bucket)


def test_first_sample_equals_observation(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b1", prompt_tokens=1000, output_tokens=200,
                     prefill_s=0.5, decode_s=2.0)
    st = l.get("b1")
    assert st.n_samples == 1
    assert st.prefill_tps == pytest.approx(2000.0)   # 1000 tok / 0.5 s
    assert st.decode_tps == pytest.approx(100.0)     # 200 tok / 2.0 s
    assert st.out_tokens_mean == pytest.approx(200.0)
    assert st.total_requests == 1
    assert st.total_tokens_out == 200


def test_ewma_moves_toward_observations(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"), alpha=0.5)
    # constant 100 tok/s: after the first sample the estimate is already right
    for _ in range(5):
        l.record_request("b", prompt_tokens=100, output_tokens=100,
                         prefill_s=0.01, decode_s=1.0)
    assert l.get("b").decode_tps == pytest.approx(100.0, rel=0.01)
    # now a slow regime: estimate must move down, not stay at 100
    for _ in range(4):
        l.record_request("b", prompt_tokens=100, output_tokens=100,
                         prefill_s=0.01, decode_s=4.0)   # 25 tok/s
    dec = l.get("b").decode_tps
    assert dec < 100.0, f"EWMA did not move toward the new regime: {dec}"
    assert 25.0 < dec < 100.0


def test_cold_load_tracked_only_when_observed(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=10, output_tokens=10,
                     prefill_s=0.01, decode_s=0.1, cold_load_s=None)
    assert l.get("b").cold_load_s == 0.0
    l.record_request("b", prompt_tokens=10, output_tokens=10,
                     prefill_s=0.01, decode_s=0.1, cold_load_s=80.0)
    assert l.get("b").cold_load_s == pytest.approx(80.0)
    l.record_load("b", 40.0)     # observed wake from elsewhere
    assert 40.0 < l.get("b").cold_load_s < 80.0


def test_zero_duration_samples_do_not_corrupt_rates(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=0, output_tokens=0,
                     prefill_s=0.0, decode_s=0.0)
    st = l.get("b")
    assert st.prefill_tps == 0.0 and st.decode_tps == 0.0
    assert st.n_samples == 1


def test_implausible_prefill_sample_is_discarded(tmp_path):
    """Regression (live-trial dashboard bug): a sticky-session prompt served
    from the engine's cache 'processes' in the timing floor - 1237 tokens in
    1 ms reads as 1.2M tok/s. That sample measured no prefill work and must
    be dropped, not averaged into the estimate."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=1237, output_tokens=10,
                     prefill_s=0.001, decode_s=0.1)     # = 1,237,000 tok/s
    assert l.get("b").prefill_tps == 0.0, "cache-hit sample poisoned prefill_tps"
    # the dropped sample teaches NOTHING, so the next real sample is the
    # first observation and sets the estimate outright - no dilution from
    # the 0 default (per-metric n_prefill_obs, hunter finding E)
    l.record_request("b", prompt_tokens=1000, output_tokens=10,
                     prefill_s=0.5, decode_s=0.1)       # = 2000 tok/s
    assert l.get("b").prefill_tps == pytest.approx(2000.0)
    # and later observations still move the estimate - the follow-up must
    # be WORK-band evidence to teach the rate (0.6.5): 800 work over a 0.5 s
    # window is 80% predicted work share (> 0.75), face 1600 tok/s pulls the
    # EWMA down toward it. (A 500-token/0.5 s sample would sit exactly on
    # the 0.5 floor-share boundary and teach nothing by design.)
    l.record_request("b", prompt_tokens=800, output_tokens=10,
                     prefill_s=0.5, decode_s=0.1)       # work share 0.8
    assert 1000.0 < l.get("b").prefill_tps < 2000.0, "EWMA not converging toward observation"
    assert l.get("b").n_samples == 3


def test_persistence_survives_restart(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    for i in range(3):
        l.record_request("s2", prompt_tokens=800, output_tokens=100 + i,
                         prefill_s=0.4, decode_s=2.0, cold_load_s=75.0)
    l.close()

    l2 = Learner(p)
    st = l2.get("s2")
    assert st.n_samples == 3
    assert st.total_requests == 3
    assert st.total_tokens_out == 303
    assert st.decode_tps == pytest.approx(50.0 + 0, rel=0.5) or st.decode_tps > 0
    assert st.cold_load_s > 0
    assert st.last_seen > 0


def test_snapshot_shape(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("a", prompt_tokens=100, output_tokens=50,
                     prefill_s=0.1, decode_s=1.0)
    snap = l.snapshot()
    assert set(snap) == {"a"}
    row = snap["a"]
    for key in ("decode_tps", "prefill_tps", "cold_load_s",
                 "out_tokens_mean", "gen_tokens_mean",
                 "n_samples", "total_requests"):
        assert key in row
    # 0.5.0 observability keys: cache evidence + robust length prediction
    for key in ("n_cache_obs", "cache_hit_rate", "cache_remainder",
                "gen_len_median", "n_len_window"):
        assert key in row
    assert row["n_cache_obs"] == 0                  # no engine cache report
    assert row["cache_hit_rate"] is None
    assert row["cache_remainder"] is None
    assert row["n_len_window"] == 1                 # 50 >= the 24 floor
    assert row["gen_len_median"] == 50.0


# ---------- reasoning-aware accounting (investigation 2026-12-22 §2.2) ----------

def test_reasoning_split_accounting(tmp_path):
    """output_tokens is ALL generated tokens (reasoning included);
    visible_tokens is the client-visible part. decode_tps counts the total
    over the generation window; out_tokens_mean stays visible-scale;
    gen_tokens_mean - the ETA scale - tracks the total."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # 400 prompt tokens: above MIN_PREFILL_SAMPLE_TOKENS so the prefill
    # sample teaches a rate (this test is about the visible/total split)
    l.record_request("b", prompt_tokens=400, output_tokens=72,
                     prefill_s=0.2, decode_s=0.72, visible_tokens=32)
    st = l.get("b")
    assert st.decode_tps == pytest.approx(100.0)       # 72 tok / 0.72 s
    assert st.prefill_tps == pytest.approx(2000.0)     # 400 tok / 0.2 s
    assert st.out_tokens_mean == pytest.approx(32.0)   # visible scale
    assert st.gen_tokens_mean == pytest.approx(72.0)   # total scale
    assert st.total_tokens_out == 72


def test_visible_tokens_default_and_junk(tmp_path):
    """No visible split (text-only backends): total == visible. Junk visible
    counts clamp to 0: no visible sample, totals still recorded.
    (32 tokens: above MIN_LENGTH_SAMPLE_TOKENS so the length means engage -
    this test is about the visible/total split, not the length floor.)"""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=10, output_tokens=32,
                     prefill_s=0.01, decode_s=0.2)
    st = l.get("b")
    assert st.out_tokens_mean == pytest.approx(32.0)
    assert st.gen_tokens_mean == pytest.approx(32.0)
    l.record_request("b", prompt_tokens=10, output_tokens=32,
                     prefill_s=0.01, decode_s=0.2, visible_tokens=-5)
    # the junk sample added no visible observation: means unmoved,
    # sample/total counters still honest
    assert st.out_tokens_mean == pytest.approx(32.0)
    assert st.gen_tokens_mean == pytest.approx(32.0)
    assert st.n_samples == 2 and st.total_tokens_out == 64


def test_legacy_db_migrates_gen_mean(tmp_path):
    """Stats DBs written before gen_mean existed must load unchanged:
    ALTER + backfill from out_mean (a lower bound), every learned value
    intact, new samples persist with the new column. No data loss."""
    import sqlite3
    p = str(tmp_path / "legacy.sqlite")
    db = sqlite3.connect(p)
    db.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
               "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
               "out_mean REAL, out_var REAL, n INTEGER, "
               "total_requests INTEGER, total_tokens_out INTEGER, "
               "last_seen REAL, n_cold_obs INTEGER)")
    db.execute("INSERT INTO stats VALUES ('s2', 35.0, 100.0, 82.0, 64.0, 9.0, "
               "4, 4, 256, 1.0, 1)")
    db.commit()
    db.close()

    l = Learner(p)
    st = l.get("s2")
    assert st.decode_tps == 35.0 and st.n_samples == 4
    assert st.out_tokens_mean == pytest.approx(64.0)
    assert st.gen_tokens_mean == pytest.approx(64.0)   # backfilled from out_mean
    l.record_request("s2", prompt_tokens=100, output_tokens=80,
                     prefill_s=0.1, decode_s=1.0, visible_tokens=40)
    l.close()

    l2 = Learner(p)
    st2 = l2.get("s2")
    assert st2.n_samples == 5
    assert st2.total_tokens_out == 336
    assert st2.gen_tokens_mean > 0
    l2.close()


# ---------- seeds act as priors, not replaceables ----------

def test_first_sample_blends_with_seed_not_replaces(tmp_path):
    """Live-trial failure: one slow outlier (3.9 tok/s) on s1 replaced its
    seeded 85 tok/s estimate outright, and routing then avoided s1 forever.
    With a seed, the first observation must move the estimate by alpha only."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("s1", prompt_tokens=400, output_tokens=64,
                     prefill_s=0.4, decode_s=16.6,      # ~3.9 tok/s outlier
                     cold_load_s=200.0,                 # wild cold obs too
                     seed_decode_tps=85.0, seed_prefill_tps=230.0,
                     seed_cold_load_s=82.0)
    st = l.get("s1")
    # decode: 0.8*85 + 0.2*3.9 = 68.9  (must NOT be 3.9, must have moved)
    assert 60.0 < st.decode_tps < 75.0, st.decode_tps
    # prefill: 400 tok / 0.4 s = 1000 tok/s vs seed 230 -> 388
    # (400 tokens: above MIN_PREFILL_SAMPLE_TOKENS, the size at which a
    # prefill sample may teach a rate at all)
    assert 370.0 < st.prefill_tps < 405.0, st.prefill_tps
    # cold: 0.8*82 + 0.2*200 = 105.6  (must NOT be 200)
    assert 100.0 < st.cold_load_s < 111.0, st.cold_load_s


def test_seed_fades_after_first_sample(tmp_path):
    """The seed is a prior, not a permanent anchor: constant real traffic
    must converge toward the observed value."""
    l = Learner(str(tmp_path / "db.sqlite"))
    for _ in range(6):
        l.record_request("b", prompt_tokens=100, output_tokens=100,
                         prefill_s=0.01, decode_s=1.0,   # 100 tok/s
                         seed_decode_tps=85.0)
    # seed weight after 6 samples = 0.8**6 = 0.26 -> estimate ~96.1
    assert l.get("b").decode_tps > 94.0, l.get("b").decode_tps


def test_seed_not_reapplied_after_restart(tmp_path):
    """Second real sample blends with the LEARNED value, never the seed."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=100, output_tokens=100,
                     prefill_s=0.01, decode_s=1.0,      # 100 tok/s -> 88
                     seed_decode_tps=85.0)
    l.close()

    l2 = Learner(p)
    l2.record_request("b", prompt_tokens=100, output_tokens=100,
                      prefill_s=0.01, decode_s=4.0,    # 25 tok/s
                      seed_decode_tps=85.0)
    dec = l2.get("b").decode_tps
    # correct: 0.8*88 + 0.2*25 = 75.4;  seed-reapplied bug: 73.0
    assert 74.0 < dec < 77.0, dec
    assert l2.get("b").n_samples == 2


def test_zero_seed_keeps_replace_first_semantics(tmp_path):
    """seed=0 means 'no knowledge' - first sample sets outright (old rule)."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=100, output_tokens=100,
                     prefill_s=0.01, decode_s=1.0,
                     seed_decode_tps=0.0)
    assert l.get("b").decode_tps == pytest.approx(100.0)


def test_reset_forgets_one_backend_and_persists(tmp_path):
    db = str(tmp_path / "db.sqlite")
    l = Learner(db)
    l.record_request("b1", prompt_tokens=1000, output_tokens=200,
                     prefill_s=0.5, decode_s=2.0)
    l.record_request("b2", prompt_tokens=1000, output_tokens=100,
                     prefill_s=1.0, decode_s=1.0)
    assert l.reset("b1") is True
    assert l.get("b2").n_samples == 1                    # others untouched
    l.close()
    # the reset survives a restart - no ghost row comes back
    l2 = Learner(db)
    assert l2.get("b2").n_samples == 1
    l2.close()
    # nothing was learned for b1: nothing to forget (checked BEFORE get(),
    # which would lazily create an empty cache entry)
    l3 = Learner(db)
    assert l3.reset("b1") is False
    assert l3.get("b1").n_samples == 0
    assert l3.reset("nope") is False
    l3.close()


def test_reset_then_relearn_starts_clean(tmp_path):
    """After a reset the seed prior is gone: the next sample sets the
    estimate outright again (re-learn after a hardware/model swap)."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b1", prompt_tokens=1000, output_tokens=200,
                     prefill_s=0.5, decode_s=2.0, seed_decode_tps=100.0)
    assert l.reset("b1")
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=1.0, decode_s=1.0, seed_decode_tps=0.0)
    st = l.get("b1")
    assert st.n_samples == 1
    assert st.decode_tps == pytest.approx(100.0)         # outright, no seed blend
    l.close()


def test_reset_all_clears_every_backend(tmp_path):
    db = str(tmp_path / "db.sqlite")
    l = Learner(db)
    l.record_request("b1", prompt_tokens=100, output_tokens=10,
                     prefill_s=1.0, decode_s=1.0)
    l.record_request("b2", prompt_tokens=100, output_tokens=10,
                     prefill_s=1.0, decode_s=1.0)
    assert l.reset_all() == 2
    assert l.snapshot() == {}
    l.close()
    l2 = Learner(db)
    assert l2.snapshot() == {}
    assert l2.reset_all() == 0
    l2.close()


# ---------- corruption + measurement-noise guards (full-codebase audit F3/F4) ----------

def test_null_db_values_load_as_defaults_and_learn(tmp_path):
    """A stats row with NULL columns (hand-edited DB, partial migration)
    used to load None floats that crashed every later EWMA with TypeError -
    taking each proxied request down with it. NULLs must load as defaults."""
    p = str(tmp_path / "db.sqlite")
    raw = sqlite3.connect(p)
    raw.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
                "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
                "out_mean REAL, out_var REAL, n INTEGER, "
                "total_requests INTEGER, total_tokens_out INTEGER, "
                "last_seen REAL, n_cold_obs INTEGER, gen_mean REAL)")
    raw.execute("INSERT INTO stats VALUES ('b1', NULL, NULL, NULL, NULL, "
                "NULL, NULL, NULL, NULL, NULL, NULL, NULL)")
    raw.commit()
    raw.close()
    l = Learner(p)
    st = l.get("b1")
    assert st.decode_tps == 0.0 and st.n_samples == 0
    l.record_request("b1", prompt_tokens=100, output_tokens=100,
                     prefill_s=0.1, decode_s=1.0)        # must not raise
    assert l.get("b1").decode_tps == pytest.approx(100.0)
    l.close()


def test_legacy_migration_with_null_out_mean_does_not_crash(tmp_path):
    """Same crash class on the upgrade path: a pre-gen_mean DB whose
    out_mean is NULL migrates gen_mean to NULL, which then crashed
    record_request on subtraction."""
    p = str(tmp_path / "db.sqlite")
    raw = sqlite3.connect(p)
    raw.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
                "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
                "out_mean REAL, out_var REAL, n INTEGER, "
                "total_requests INTEGER, total_tokens_out INTEGER, "
                "last_seen REAL, n_cold_obs INTEGER)")
    raw.execute("INSERT INTO stats VALUES ('b2', 50.0, 100.0, 5.0, NULL, "
                "NULL, 3, 3, 100, 1.0, 0)")
    raw.commit()
    raw.close()
    l = Learner(p)                       # runs the gen_mean migration
    st = l.get("b2")
    assert st.gen_tokens_mean == 0.0
    # 32 tokens: above MIN_LENGTH_SAMPLE_TOKENS so the migration path is
    # exercised all the way through the length gate (20 would now teach
    # nothing and mask a crash in the gated branch)
    l.record_request("b2", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.1, decode_s=0.4)
    assert st.gen_tokens_mean > 0
    l.close()


def test_tiny_response_does_not_poison_decode_rate(tmp_path):
    """Regression (audit F4): a 1-token reply finishes inside the 1 ms
    timing floor and reads 1000 tok/s. One such sample moved a learned
    85 tok/s estimate to 268 in a single sample and sent the router to
    the wrong box. Samples below MIN_DECODE_SAMPLE_TOKENS still count
    (totals, lengths) but must not teach decode speed."""
    l = Learner(str(tmp_path / "db.sqlite"))
    for _ in range(5):
        l.record_request("b", prompt_tokens=100, output_tokens=85,
                         prefill_s=0.05, decode_s=1.0, seed_decode_tps=85.0)
    before = l.get("b").decode_tps
    assert before == pytest.approx(85.0, rel=0.01)
    l.record_request("b", prompt_tokens=100, output_tokens=1,
                     prefill_s=0.05, decode_s=0.001)     # floored -> 1000 tok/s
    st = l.get("b")
    assert st.decode_tps == pytest.approx(before, rel=0.01), \
        f"tiny sample moved the EWMA: {before} -> {st.decode_tps}"
    assert st.total_requests == 6          # request still counted
    l.record_request("b", prompt_tokens=100, output_tokens=40,
                     prefill_s=0.05, decode_s=0.5)       # 80 tok/s, real size
    assert l.get("b").decode_tps < before  # and real samples still teach
    l.close()


def test_tiny_sample_does_not_consume_first_decode_slot(tmp_path):
    """Review finding (diff pass #1): the floor gate must not also eat the
    'first observation' slot. Keyed off the global n_samples, a gated tiny
    sample made the NEXT real sample look like a later one - diluting
    against the 0 default and skipping the seed prior, so a fresh box whose
    first replies are short ("say ok" smoke tests) would be trusted at a
    fraction of its real speed and routed around. The per-metric counter
    keeps the first real sample first, and persists across restarts."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=10, output_tokens=3,
                     prefill_s=0.001, decode_s=0.001)      # tiny -> skipped
    l.record_request("b", prompt_tokens=100, output_tokens=85,
                     prefill_s=0.05, decode_s=1.0, seed_decode_tps=85.0)
    st = l.get("b")
    assert st.decode_tps == pytest.approx(85.0, rel=0.01)  # seed blend, not 17.0
    assert st.n_samples == 2 and st.n_decode_obs == 1
    l.close()
    l2 = Learner(p)                       # restart: counter persisted
    l2.record_request("b", prompt_tokens=100, output_tokens=85,
                      prefill_s=0.05, decode_s=1.0, seed_decode_tps=85.0)
    assert l2.get("b").decode_tps == pytest.approx(85.0, rel=0.01)
    l2.close()


def test_decode_counter_backfill_on_legacy_db(tmp_path):
    """Migration backfill: a pre-counter DB that already learned a rate
    must NOT treat its next sample as a first observation (position = the
    old global sample count), while a machine that never learned a rate
    (decode_tps 0 - all traffic sub-floor) still starts from scratch so
    its first real sample blends with the seed."""
    p = str(tmp_path / "legacy.sqlite")
    raw = sqlite3.connect(p)
    raw.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
                "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
                "out_mean REAL, out_var REAL, n INTEGER, "
                "total_requests INTEGER, total_tokens_out INTEGER, "
                "last_seen REAL, n_cold_obs INTEGER)")
    raw.execute("INSERT INTO stats VALUES ('warm', 85.0, 100.0, 5.0, 64.0, 9.0, "
                "4, 4, 256, 1.0, 2)")
    raw.execute("INSERT INTO stats VALUES ('cold', 0.0, 0.0, 0.0, 0.0, 0.0, "
                "7, 7, 70, 1.0, 0)")
    raw.commit()
    raw.close()
    l = Learner(p)
    st_w, st_c = l.get("warm"), l.get("cold")
    assert st_w.n_decode_obs == 4        # backfilled from n
    assert st_c.n_decode_obs == 0        # never learned a rate: from scratch
    l.record_request("warm", prompt_tokens=100, output_tokens=40,
                     prefill_s=0.05, decode_s=0.5)          # 80 tok/s
    assert st_w.decode_tps == pytest.approx(0.8 * 85 + 0.2 * 80)   # dilutes
    l.record_request("cold", prompt_tokens=100, output_tokens=40,
                     prefill_s=0.05, decode_s=0.5, seed_decode_tps=50.0)
    assert st_c.decode_tps == pytest.approx(0.8 * 50 + 0.2 * 80)   # seed-blended first
    l.close()


def test_tiny_prefill_sample_does_not_consume_first_slot(tmp_path):
    """Hunter finding E: the plausibility gate drops prompt-cache noise (a
    tiny prompt inside the timing floor measures >50_000 tok/s), but the
    dropped sample still advanced n_samples - so the next real sample saw a
    "later" position, diluted against the 0 default and skipped the seed
    prior: a seeded box read 6x slower on prefill (800 vs 4800 tok/s in the
    repro) and the router avoided it. The per-metric counter keeps the
    first real sample first."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    for _ in range(3):            # 10 tok in 0.1 ms = 100_000 tok/s: cache noise
        l.record_request("b", prompt_tokens=10, output_tokens=3,
                         prefill_s=0.0001, decode_s=0.001)
    l.record_request("b", prompt_tokens=4000, output_tokens=40,
                     prefill_s=1.0, decode_s=0.5, seed_prefill_tps=5000.0)
    st = l.get("b")
    # seed-blended first observation: 0.8*5000 + 0.2*4000 = 4800, not 800
    assert st.prefill_tps == pytest.approx(0.8 * 5000 + 0.2 * 4000)
    assert st.n_prefill_obs == 1
    l.close()


def test_prefill_counter_backfill_on_legacy_db(tmp_path):
    """Migration backfill, prefill side: a row that learned a prefill rate
    sits at its sample-count position; a row that never learned one
    (prefill_tps 0) starts from scratch so its first real sample blends
    with the seed."""
    p = str(tmp_path / "legacy.sqlite")
    raw = sqlite3.connect(p)
    raw.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
                "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
                "out_mean REAL, out_var REAL, n INTEGER, "
                "total_requests INTEGER, total_tokens_out INTEGER, "
                "last_seen REAL, n_cold_obs INTEGER)")
    raw.execute("INSERT INTO stats VALUES ('warm', 85.0, 100.0, 5.0, 64.0, 9.0, "
                "4, 4, 256, 1.0, 2)")
    raw.execute("INSERT INTO stats VALUES ('cold', 0.0, 0.0, 0.0, 0.0, 0.0, "
                "7, 7, 70, 1.0, 0)")
    raw.commit()
    raw.close()
    l = Learner(p)
    assert l.get("warm").n_prefill_obs == 4
    assert l.get("cold").n_prefill_obs == 0
    l.close()


def test_migration_is_atomic_on_crash_midway(tmp_path, monkeypatch):
    """Regression (final review): Python's sqlite3 autocommits DDL outside
    an explicit transaction - a crash between an ALTER TABLE and its
    backfill UPDATE used to leave the column present-but-unbackfilled, and
    the `if col not in cols` guard then skipped the fix on every later
    open (rows kept DEFAULT 0 instead of the backfilled value). The
    create+migrate block is one transaction now: a mid-migration failure
    must leave the legacy DB completely untouched, and a later normal open
    must migrate it cleanly with intact backfill."""
    p = str(tmp_path / "legacy.sqlite")
    raw = sqlite3.connect(p)
    raw.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
                "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
                "out_mean REAL, out_var REAL, n INTEGER, "
                "total_requests INTEGER, total_tokens_out INTEGER, "
                "last_seen REAL, n_cold_obs INTEGER)")
    raw.execute("INSERT INTO stats VALUES ('warm', 85.0, 100.0, 5.0, 64.0, 9.0, "
                "4, 4, 256, 1.0, 2)")
    raw.commit()
    raw.close()

    import wp.stats as stats_mod

    class _Boom(Exception):
        pass

    real_connect = sqlite3.connect
    alters = {"n": 0}

    class _Conn:
        """Proxies a real connection; blows up on the second ALTER TABLE."""
        def __init__(self, conn):
            self._c = conn

        def execute(self, sql, *args, **kw):
            if "ADD COLUMN" in sql:
                alters["n"] += 1
                if alters["n"] == 2:
                    raise _Boom("simulated crash between ALTER and UPDATE")
            return self._c.execute(sql, *args, **kw)

        def __getattr__(self, name):
            return getattr(self._c, name)

    monkeypatch.setattr(stats_mod.sqlite3, "connect",
                        lambda *a, **k: _Conn(real_connect(*a, **k)))
    with pytest.raises(_Boom):
        Learner(p)

    # the failed migration must have left NO partial columns behind
    cols = {r[1] for r in sqlite3.connect(p).execute("PRAGMA table_info(stats)")}
    assert cols == {"backend_id", "decode_tps", "prefill_tps", "cold_load_s",
                    "out_mean", "out_var", "n", "total_requests",
                    "total_tokens_out", "last_seen", "n_cold_obs"}, \
        f"partial migration survived the crash: {cols}"

    # a normal open migrates cleanly with the backfill intact
    monkeypatch.undo()
    l = Learner(p)
    st = l.get("warm")
    assert st.decode_tps == 85.0
    assert st.n_decode_obs == 4 and st.n_prefill_obs == 4   # backfilled from n
    cols2 = {r[1] for r in sqlite3.connect(p).execute("PRAGMA table_info(stats)")}
    assert {"gen_mean", "n_decode_obs", "n_prefill_obs"} <= cols2
    l.close()


# ---------- 0.4.1: cache de-contamination, length floor, overrun learning ----------

def test_prefill_rate_learns_from_uncached_tokens_only(tmp_path):
    """Storm fix 1: the prefill rate comes from the UNCACHED tokens only.
    The old 0.4.1 guard skipped samples at >=50% cache reuse, but 20-49%
    reuse still inflated the rate up to 2x (rate = full prompt / a window
    that only processed the uncached part) - the s2 overestimate that
    started the cancel storm. Now the work is prompt-cached exactly, and a
    tiny uncached remainder measures cache-lookup speed rather than
    processing, so it is skipped - without consuming the first-observation
    slot (the per-metric counter pattern).

    0.6.5 semantics: rate teaching happens in the WORK band only (predicted
    work share > 0.75 - a window that is mostly prefill WORK). Floor-
    dominated windows no longer drag the rate down: they teach
    prefill_floor_s instead (the floor-band step at the end of this test).
    The uncached-only discipline is unchanged inside the work band."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # cold, unreported: the full prompt is the work (old behaviour kept)
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.2, decode_s=0.32)          # 2000 tok/s
    assert l.get("b").prefill_tps == pytest.approx(2000.0)
    # work-dominated sample, 70% cached: the rate comes from the 2800
    # UNCACHED tokens, not the full 4000. Predicted work share is
    # (2800/2000)/1.6 = 0.875 > 0.75 -> WORK band, floor 0:
    # rate = 2800/1.6 = 1750 -> 0.8*2000 + 0.2*1750 = 1950.
    # (Full-prompt teaching would give 4000/1.6 = 2500 -> 2100.)
    l.record_request("b", prompt_tokens=4000, output_tokens=32,
                     prefill_s=1.6, decode_s=0.32, cached_tokens=1200)
    assert l.get("b").prefill_tps == pytest.approx(1950.0)
    assert l.get("b").prefill_floor_s == pytest.approx(0.0)  # no floor evidence
    # tiny uncached remainder (4 of 4000): cache-lookup speed, not work ->
    # skipped, observation slot preserved
    l.record_request("b", prompt_tokens=4000, output_tokens=32,
                     prefill_s=0.001, decode_s=0.32, cached_tokens=3996)
    assert l.get("b").prefill_tps == pytest.approx(1950.0)
    assert l.get("b").n_prefill_obs == 2
    # cached > reported prompt (engine quirk): zero work -> skipped
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.001, decode_s=0.32, cached_tokens=450)
    assert l.get("b").prefill_tps == pytest.approx(1950.0)
    # the work floor boundary: exactly MIN_PREFILL_SAMPLE_TOKENS uncached is
    # ELIGIBLE (not skipped) - but with rate 1950 a 0.4 s window is mostly
    # NOT work (share (128/1950)/0.4 = 0.16 < 0.5), so 0.6.5 attributes it
    # to the FLOOR: the unexplained 0.4 - 128/1950 s becomes floor evidence
    # and the rate is left alone. (Pre-0.6.5 this sample dragged the rate to
    # 0.8*1950 + 0.2*320 - exactly the contamination 0.6.5 removes.)
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.4, decode_s=0.32, cached_tokens=272)
    st = l.get("b")
    assert st.prefill_tps == pytest.approx(1950.0)          # rate untouched
    assert st.prefill_floor_s == pytest.approx(0.4 - 128 / 1950.0)
    assert st.n_floor_obs == 1 and st.n_prefill_obs == 2    # per-metric slots
    l.close()


def test_prefill_floor_blocks_overhead_biased_samples(tmp_path):
    """0.5.0 workstream C: the measured prefill window carries a fixed
    overhead (network, scheduling, wake residue), so a sample whose work is
    small against it is BIASED LOW - rate = work / (work/true + overhead)
    < true rate, systematically. The live s2 box learned ~308 tok/s against
    an engine truth of ~470-506: cache-hit leftovers above the old 32-token
    floor dragged the EWMA down one overhead-dominated sample at a time.
    Samples below MIN_PREFILL_SAMPLE_TOKENS (128) teach nothing and keep
    the first-observation slot free; one token below the floor is out, the
    floor itself is in."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # one token below the floor: 127 uncached -> skipped entirely
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32, cached_tokens=273)
    assert l.get("b").prefill_tps == 0.0
    assert l.get("b").n_prefill_obs == 0       # slot preserved for a real one
    # the first OBSERVATION is a valid sample: it must set/blended with the
    # seed outright, never dilute against the 0 default (the gated-first-
    # sample bug class - confirmed fixed on main, kept fixed here)
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.8, decode_s=0.32,  # 500 tok/s
                     seed_prefill_tps=400.0)
    assert l.get("b").prefill_tps == pytest.approx(0.8 * 400 + 0.2 * 500)
    assert l.get("b").n_prefill_obs == 1
    # recovery: a later valid sample blends normally; a sub-floor sample in
    # between changes nothing (no poisoning path remains)
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.02, decode_s=0.32, cached_tokens=390)  # 10 work
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)                        # 400 tok/s
    assert l.get("b").prefill_tps == pytest.approx(0.8 * 420 + 0.2 * 400)
    assert l.get("b").n_prefill_obs == 2
    l.close()


def test_prefill_learning_is_backend_isolated(tmp_path):
    """0.5.0 workstream C: no cross-backend inheritance - one backend's
    tiny/valid samples never move another backend's prefill estimate."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("a", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.4, decode_s=0.32)     # 1000 tok/s on a
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.001, decode_s=0.32, cached_tokens=399)  # junk-ish
    assert l.get("a").prefill_tps == pytest.approx(1000.0)
    assert l.get("b").prefill_tps == 0.0
    assert l.get("b").n_prefill_obs == 0
    l.close()


# ---------- 0.5.0 workstream A: engine-reported cache evidence ----------

def test_cache_evidence_hit_miss_unknown(tmp_path):
    """The engine's cache report is the only trustworthy cache signal, and
    the three states must stay distinct: cached>0 = confirmed hit, cached=0
    = confirmed miss (real evidence of remainder 1.0), cached=None =
    UNKNOWN - updates nothing, because unknown is not a hit."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # unknown: the engine reports no cache state at all
    l.record_request("b", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32)
    st = l.get("b")
    assert st.n_cache_obs == 0 and st.n_cache_hits == 0
    assert st.cache_remainder == 0.0 and st.cache_obs_at == 0.0
    # confirmed miss: the engine reported 0 of 1000 cached
    l.record_request("b", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32, cached_tokens=0)
    st = l.get("b")
    assert st.n_cache_obs == 1 and st.n_cache_hits == 0
    assert st.cache_remainder == pytest.approx(1.0)   # first obs sets outright
    assert st.cache_obs_at > 0.0
    # confirmed hit: 800 of 1000 served from cache -> remainder 0.2
    l.record_request("b", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, cached_tokens=800)
    st = l.get("b")
    assert st.n_cache_obs == 2 and st.n_cache_hits == 1
    assert st.cache_remainder == pytest.approx(0.8 * 1.0 + 0.2 * 0.2)
    l.close()


def test_cache_remainder_shrinkage_threshold_and_floor(tmp_path):
    """Confidence gating with shrinkage: below CACHE_MIN_OBS evidenced
    requests the learned value is not used at all (None -> the router keeps
    its static inference); above it the EWMA carries weight
    w = n/(n+CACHE_SHRINK_K) against the prior, and MIN_PREFILL_REMAINDER
    caps the discount no matter how much reuse the telemetry shows."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # four full hits: below the threshold the learned value stays unused
    for _ in range(4):
        l.record_request("b", prompt_tokens=1000, output_tokens=32,
                         prefill_s=0.02, decode_s=0.32, cached_tokens=1000)
    assert l.cache_remainder("b", prior=0.15) is None
    assert l.get("b").n_cache_obs == 4
    # the fifth crosses it: the EWMA is 0.0 (every obs a full hit), shrunk
    # toward the static prior by w = 5/13
    l.record_request("b", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.02, decode_s=0.32, cached_tokens=1000)
    assert l.get("b").cache_remainder == pytest.approx(0.0)
    r = l.cache_remainder("b", prior=0.15)
    assert r == pytest.approx((5 / 13) * 0.0 + (8 / 13) * 0.15)
    # the floor binds when the prior itself is aggressive: max 95% credit
    assert l.cache_remainder("b", prior=0.0) == pytest.approx(MIN_PREFILL_REMAINDER)
    # a mixed workload lands between: 6 misses (remainder 1.0 each) then
    # 4 hits at 90% reuse (remainder 0.1 each). EWMA: 1.0 held by the
    # misses, then 4 steps of 0.8x + 0.2*0.1 -> 0.46864 at n=10.
    l2 = Learner(str(tmp_path / "m.sqlite"))
    for _ in range(6):
        l2.record_request("m", prompt_tokens=1000, output_tokens=32,
                          prefill_s=0.5, decode_s=0.32, cached_tokens=0)
    for _ in range(4):
        l2.record_request("m", prompt_tokens=1000, output_tokens=32,
                          prefill_s=0.05, decode_s=0.32, cached_tokens=900)
    assert l2.get("m").cache_remainder == pytest.approx(0.46864)
    r = l2.cache_remainder("m", prior=0.15)
    assert r == pytest.approx((10 * 0.46864 + 8 * 0.15) / 18)
    # a backend that mostly misses gets LESS credit than the static
    # inference assumed - the telemetry overrides the guess in both
    # directions, it does not just polish it
    assert r > 0.15
    l.close()
    l2.close()


def test_cache_remainder_stale_evidence_dropped(tmp_path):
    """Evidence older than CACHE_MAX_AGE_S must not bias credit forever: a
    box whose cache reporting stopped (or whose workload regime changed)
    falls back to the caller's static inference (None), and a legacy row
    migrated without a timestamp never claims evidence either. Fixed
    timestamps keep the test deterministic - no wall-clock dependence."""
    l = Learner(str(tmp_path / "db.sqlite"))
    for _ in range(6):
        l.record_request("b", prompt_tokens=1000, output_tokens=32,
                         prefill_s=0.02, decode_s=0.32, cached_tokens=1000)
    st = l.get("b")
    assert l.cache_remainder("b", prior=0.15) is not None
    st.cache_obs_at = 1_000_000.0
    assert l.cache_remainder("b", prior=0.15,
                             now=1_000_000.0 + CACHE_MAX_AGE_S) is not None
    assert l.cache_remainder("b", prior=0.15,
                             now=1_000_000.0 + CACHE_MAX_AGE_S + 1) is None
    st.cache_obs_at = 0.0                       # never timestamped
    assert l.cache_remainder("b", prior=0.15, now=1_000_000.0) is None
    l.close()


def test_cache_evidence_backend_isolated(tmp_path):
    """0.5.0 workstream A: evidence never crosses backends - and querying
    an unknown backend creates no row (the query must not materialize
    stats)."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("a", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32, cached_tokens=0)     # miss on a
    l.record_request("b", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32, cached_tokens=500)  # half hit on b
    assert l.get("a").n_cache_obs == 1 and l.get("a").n_cache_hits == 0
    assert l.get("a").cache_remainder == pytest.approx(1.0)
    assert l.get("b").n_cache_obs == 1 and l.get("b").n_cache_hits == 1
    assert l.get("b").cache_remainder == pytest.approx(0.5)
    assert l.cache_remainder("nobody", prior=0.15) is None
    assert "nobody" not in l.snapshot()
    l.close()


def test_cache_evidence_malformed_clamped(tmp_path):
    """Junk cache reports must not produce absurd remainders: cached above
    the reported prompt clamps to a full hit; a negative report (the
    proxy's parser rejects it, the learner clamps defensively) reads as a
    miss; a zero prompt carries no evidence (the ratio is undefined)."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32, cached_tokens=500)
    st = l.get("b")
    assert st.n_cache_obs == 1 and st.n_cache_hits == 1
    assert st.cache_remainder == pytest.approx(0.0)
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32, cached_tokens=-7)
    assert st.n_cache_obs == 2 and st.n_cache_hits == 1     # clamped to 0: miss
    assert st.cache_remainder == pytest.approx(0.8 * 0.0 + 0.2 * 1.0)
    l.record_request("b", prompt_tokens=0, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32, cached_tokens=0)
    assert st.n_cache_obs == 2                              # no evidence
    l.close()


def test_cache_evidence_persists_restart(tmp_path):
    """The cache-evidence state survives a restart like every other learned
    value - and a below-threshold backend is still None after reload."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32, cached_tokens=0)
    l.record_request("b", prompt_tokens=1000, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, cached_tokens=800)
    l.close()
    l2 = Learner(p)
    st = l2.get("b")
    assert st.n_cache_obs == 2 and st.n_cache_hits == 1
    assert st.cache_remainder == pytest.approx(0.8 * 1.0 + 0.2 * 0.2)
    assert st.cache_obs_at > 0.0
    assert l2.cache_remainder("b", prior=0.15) is None   # below threshold
    l2.close()


# ---------- 0.5.0 workstream B: robust recency-aware output length ----------

def _feed_lens(l, bid, n, out_tokens, decode_tps=100.0):
    """n completions of `out_tokens` generated tokens on bid at a clean
    decode rate (so the decode EWMA stays put while the tests focus on
    length)."""
    for _ in range(n):
        l.record_request(bid, prompt_tokens=400, output_tokens=out_tokens,
                         prefill_s=0.2, decode_s=out_tokens / decode_tps)


def test_len_estimate_robust_to_outliers(tmp_path):
    """The live failure this workstream fixes: gen_tokens_mean (an EWMA) is
    not outlier-resistant - a handful of 2,300-token completions against a
    ~770-token median dragged the learned length up ~2x and every decode
    ETA with it. The window median ignores the outliers; the thin-window
    shrinkage (w = n/(n+K) against the configured default) is the ONLY
    pull away from the median, and it is bounded."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # 20 typical completions cycling 750-790 (median 770) ...
    for i in range(20):
        out = 750 + (i % 5) * 10
        l.record_request("b", prompt_tokens=400, output_tokens=out,
                         prefill_s=0.2, decode_s=out / 100.0)
    # ... plus three 2,300+ outliers
    for out in (2300, 2450, 2600):
        l.record_request("b", prompt_tokens=400, output_tokens=out,
                         prefill_s=0.2, decode_s=out / 100.0)
    st = l.get("b")
    # the EWMA got dragged up - that is the 0.4.x bug, kept for contrast
    assert st.gen_tokens_mean > 1200
    # the robust estimate stays near the workload: n=23 < LEN_WINDOW_N, so
    # w = 23/31 of the median (770) + 8/31 of the default (400)
    est = l.gen_len_estimate("b", fallback=400)
    assert est == pytest.approx((23 * 770 + 8 * 400) / 31)
    assert est < 800, "outliers dragged the estimate"
    assert est > 600, "estimate collapsed toward the default"
    l.close()


def test_len_estimate_follows_regime_shifts(tmp_path):
    """Recency awareness: the ring holds the MOST RECENT completions, so a
    workload regime shift flushes within LEN_WINDOW_N completions - in
    both directions - with no manual reset. A full window predicts its
    median outright (no shrinkage bias on thick evidence)."""
    l = Learner(str(tmp_path / "db.sqlite"))
    _feed_lens(l, "b", LEN_WINDOW_N, 1500)
    assert l.gen_len_estimate("b", fallback=400) == pytest.approx(1500.0)
    # long -> short: 24 short completions evict the long regime past the
    # median point (even n: the two middle samples are both short)
    _feed_lens(l, "b", 24, 700)
    assert l.gen_len_estimate("b", fallback=400) == pytest.approx(700.0)
    # and fully flushed after a full ring of the new regime
    _feed_lens(l, "b", LEN_WINDOW_N - 24, 700)
    assert l.get("b").len_window == [700.0] * LEN_WINDOW_N
    assert l.gen_len_estimate("b", fallback=400) == pytest.approx(700.0)
    # short -> long: the same in the other direction
    _feed_lens(l, "b", LEN_WINDOW_N, 1600)
    assert l.gen_len_estimate("b", fallback=400) == pytest.approx(1600.0)
    l.close()


def test_len_estimate_small_samples_shrink_to_default(tmp_path):
    """Cold start and thin windows: with nothing learned at all the
    estimate is 0.0 (the caller uses the configured default); one first
    completion - normal or an outlier - cannot whipsaw the ETA because a
    thin window carries weight w = n/(n+LEN_SHRINK_K) against the default;
    and an upgraded fleet (empty window, established EWMA from before the
    migration) degrades to that EWMA until fresh completions refill."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # nothing learned: the caller's default stands
    assert l.gen_len_estimate("b", fallback=400) == 0.0
    assert l.gen_len_estimate("nobody", fallback=400) == 0.0
    # one normal first completion: heavily shrunk toward the default
    _feed_lens(l, "b", 1, 800)
    assert l.gen_len_estimate("b", fallback=400) == pytest.approx(
        (800 + 8 * 400) / 9)
    # one outlier first completion: bounded, NOT 2400
    l2 = Learner(str(tmp_path / "c.sqlite"))
    _feed_lens(l2, "c", 1, 2400)
    est = l2.gen_len_estimate("c", fallback=400)
    assert est == pytest.approx((2400 + 8 * 400) / 9)
    assert est < 700, "a single outlier swung the estimate"
    # three samples with an outlier: the median ignores it (800, not 2400)
    l2.record_request("c", prompt_tokens=400, output_tokens=700,
                      prefill_s=0.2, decode_s=7.0)
    l2.record_request("c", prompt_tokens=400, output_tokens=800,
                      prefill_s=0.2, decode_s=8.0)
    est = l2.gen_len_estimate("c", fallback=400)
    assert est == pytest.approx((3 * 800 + 8 * 400) / 11)
    # upgraded fleet: window empty but the EWMA established -> continuity
    st = l.get("b")
    st.len_window = []
    st.gen_tokens_mean = 1200.0
    assert l.gen_len_estimate("b", fallback=400) == pytest.approx(1200.0)
    l.close()
    l2.close()


def test_len_estimate_backend_isolated(tmp_path):
    """0.5.0 workstream B: windows never cross backends - one box's long
    completions cannot inflate another box's length prediction, and
    querying an unknown backend materializes nothing."""
    l = Learner(str(tmp_path / "db.sqlite"))
    _feed_lens(l, "a", LEN_WINDOW_N, 1500)
    _feed_lens(l, "b", LEN_WINDOW_N, 600)
    assert l.gen_len_estimate("a", fallback=400) == pytest.approx(1500.0)
    assert l.gen_len_estimate("b", fallback=400) == pytest.approx(600.0)
    assert l.gen_len_estimate("nobody", fallback=400) == 0.0
    assert "nobody" not in l.snapshot()
    l.close()


def test_len_window_keeps_gen_scale_and_length_floor(tmp_path):
    """Category discipline and exclusions: the window stores TOTAL
    generated lengths (reasoning included - the decode_tps/ETA scale),
    while the visible-only EWMA stays on its own scale; probe-sized
    completions (below MIN_LENGTH_SAMPLE_TOKENS) teach nothing and never
    enter the window, and the boundary sample does."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # reasoning-heavy completion: 2000 reasoning + 300 visible = 2300 total
    l.record_request("b", prompt_tokens=400, output_tokens=2300,
                     prefill_s=0.2, decode_s=23.0, visible_tokens=300)
    st = l.get("b")
    assert st.len_window == [2300.0], "window must carry the GEN total"
    assert st.out_tokens_mean == pytest.approx(300.0)   # visible scale kept
    # probe-sized completion: no window entry, no length teaching
    l.record_request("b", prompt_tokens=400, output_tokens=10,
                     prefill_s=0.2, decode_s=0.1)
    assert st.len_window == [2300.0]
    # the boundary sample (exactly MIN_LENGTH_SAMPLE_TOKENS) does enter
    l.record_request("b", prompt_tokens=400,
                     output_tokens=MIN_LENGTH_SAMPLE_TOKENS,
                     prefill_s=0.2, decode_s=0.24)
    assert st.len_window == [2300.0, float(MIN_LENGTH_SAMPLE_TOKENS)]
    l.close()


def test_len_window_persists_and_migrates(tmp_path):
    """The window round-trips through a restart like every other learned
    value; a legacy row (pre-0.5.0 schema, no len_window column) migrates
    to an empty window with EWMA continuity; malformed CSV entries are
    skipped, never fatal."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    _feed_lens(l, "b", 5, 780)
    l.close()
    l2 = Learner(p)
    assert l2.get("b").len_window == [780.0] * 5
    # n=5 < LEN_WINDOW_N: w = 5/13 of the median + 8/13 of the default
    assert l2.gen_len_estimate("b", fallback=400) == pytest.approx(
        (5 * 780 + 8 * 400) / 13)
    l2.close()
    # legacy schema: 12-column table, learned EWMA, no window column
    p2 = str(tmp_path / "legacy.sqlite")
    raw = sqlite3.connect(p2)
    raw.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
                "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
                "out_mean REAL, out_var REAL, n INTEGER, "
                "total_requests INTEGER, total_tokens_out INTEGER, "
                "last_seen REAL, n_cold_obs INTEGER, gen_mean REAL)")
    raw.execute("INSERT INTO stats VALUES ('b', 80, 500, 0, 300, 0, 5, "
                "5, 3850, 1000000, 0, 1200)")
    raw.commit()
    raw.close()
    l3 = Learner(p2)
    st = l3.get("b")
    assert st.len_window == [] and st.gen_tokens_mean == 1200.0
    assert l3.gen_len_estimate("b", fallback=400) == pytest.approx(1200.0)
    # malformed CSV: junk entries skipped, valid ones kept
    st.len_window = _parse_len_window("700,junk,,800,abc")
    assert st.len_window == [700.0, 800.0]
    st.len_window = _parse_len_window(None)
    assert st.len_window == []
    l3.close()


def test_len_window_csv_roundtrip_trims_to_ring(tmp_path):
    """The persisted CSV keeps at most LEN_WINDOW_N entries on load (a
    hand-edited or oversized window cannot grow the median cost) and the
    snapshot exposes the median + window fill as diagnostics."""
    l = Learner(str(tmp_path / "db.sqlite"))
    big = ",".join(str(float(i)) for i in range(LEN_WINDOW_N + 10))
    raw_vals = _parse_len_window(big)
    assert len(raw_vals) == LEN_WINDOW_N
    assert raw_vals[0] == 10.0          # oldest entries trimmed
    l.close()
    l2 = Learner(str(tmp_path / "d.sqlite"))
    _feed_lens(l2, "b", 3, 800)
    snap = l2.snapshot()["b"]
    assert snap["gen_len_median"] == pytest.approx(800.0)
    assert snap["n_len_window"] == 3
    l2.close()


def test_length_floor_holds_the_first_observation_slot(tmp_path):
    """0.4.1 fix 2 (length means): probe-sized completions (health checks,
    1-10 token pings) dragged out_tokens_mean / gen_tokens_mean toward
    noise - every ETA the router prices shrank with them. Sub-floor
    samples still count (n, totals) but teach no length and - like the
    decode floor - must not consume the first-observation slot."""
    l = Learner(str(tmp_path / "db.sqlite"))
    for _ in range(3):
        l.record_request("b", prompt_tokens=10, output_tokens=4,
                         prefill_s=0.01, decode_s=0.05)
    st = l.get("b")
    assert st.n_samples == 3                  # still counted
    assert st.out_tokens_mean == 0.0 and st.gen_tokens_mean == 0.0
    assert st.n_len_obs == 0                  # slot preserved
    # the first REAL completion seeds the means outright
    l.record_request("b", prompt_tokens=10, output_tokens=100,
                     prefill_s=0.01, decode_s=1.0)
    assert st.out_tokens_mean == pytest.approx(100.0)
    assert st.gen_tokens_mean == pytest.approx(100.0)
    assert st.n_len_obs == 1
    # later samples blend at alpha
    l.record_request("b", prompt_tokens=10, output_tokens=50,
                     prefill_s=0.01, decode_s=0.5)
    assert st.out_tokens_mean == pytest.approx(90.0)   # 0.8 * 100 + 0.2 * 50
    assert st.gen_tokens_mean == pytest.approx(90.0)
    l.close()


def test_length_gate_zero_visible_still_teaches_gen(tmp_path):
    """Reasoning-only completions above the floor: no visible sample, but
    the total scale (the ETA scale) must still learn."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=10, output_tokens=30,
                     prefill_s=0.01, decode_s=0.3, visible_tokens=0)
    st = l.get("b")
    assert st.out_tokens_mean == 0.0
    assert st.gen_tokens_mean == pytest.approx(30.0)
    assert st.n_len_obs == 1
    l.close()


def test_legacy_migration_backfills_n_len_obs(tmp_path):
    """The n_len_obs migration: rows whose means absorbed every sample sit
    at their sample-count position; rows that never learned a length start
    from scratch so their first real sample seeds outright."""
    import sqlite3
    p = str(tmp_path / "legacy.sqlite")
    db = sqlite3.connect(p)
    db.execute("CREATE TABLE stats (backend_id TEXT PRIMARY KEY, "
               "decode_tps REAL, prefill_tps REAL, cold_load_s REAL, "
               "out_mean REAL, out_var REAL, n INTEGER, "
               "total_requests INTEGER, total_tokens_out INTEGER, "
               "last_seen REAL, n_cold_obs INTEGER)")
    db.execute("INSERT INTO stats VALUES ('learned', 100.0, 2000.0, 0.0, "
               "40.0, 25.0, 7, 7, 280, 1.0, 0)")
    db.execute("INSERT INTO stats VALUES ('probes', 0.0, 0.0, 0.0, "
               "0.0, 0.0, 9, 9, 36, 1.0, 0)")
    db.commit()
    db.close()
    l = Learner(p)
    assert l.get("learned").n_len_obs == 7
    assert l.get("probes").n_len_obs == 0
    l.close()


def test_record_overrun_pulls_toward_the_bound(tmp_path):
    """0.4.1 fix 3: a watchdog kill bounds prefill speed from above
    (censored observation). The FIRST kill is a gentle alpha step toward
    the bound; a consecutive kill with no completion between escalates to
    a full pull onto the bound (see the kill-streak test below) - the
    retry-storm escape the live 0.4.0 fleet needed."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32, seed_prefill_tps=1500.0)
    assert l.get("b").prefill_tps == pytest.approx(1500.0)
    bound = 600 / 3.4                          # ~= 176 tok/s
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)
    st = l.get("b")
    assert st.prefill_tps == pytest.approx(0.8 * 1500 + 0.2 * bound)
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)   # escalates
    assert st.prefill_tps == pytest.approx(max(bound, 1.0))  # full pull
    l.close()


def test_record_overrun_guards(tmp_path):
    """The safety rails on censored learning: a SINGLE kill never seeds an
    unlearned estimate (two consecutive kills do - the censored-seed test
    below), never pull UP, ignore nonsense inputs, never sink below the
    1.0 tok/s floor."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # no learned rate -> a SINGLE kill must not seed one (weak evidence:
    # the router's seed prior stays in charge; the escalation-point seed
    # is tested in test_overrun_seeds_censored_bound_when_nothing_learned)
    l.record_overrun("fresh", prompt_tokens=600, window_s=3.4)
    assert l.get("fresh").prefill_tps == 0.0
    # bound above the estimate -> no signal (or a mislabelled cold window):
    # leave the estimate alone
    l.record_request("b", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32, seed_prefill_tps=500.0)
    before = l.get("b").prefill_tps             # 0.8 * 500 + 0.2 * 1500 = 700
    l.record_overrun("b", prompt_tokens=10000, window_s=1.0)   # bound 10000
    assert l.get("b").prefill_tps == before
    # nonsense inputs ignored
    l.record_overrun("b", prompt_tokens=0, window_s=3.4)
    l.record_overrun("b", prompt_tokens=600, window_s=0)
    l.record_overrun("b", prompt_tokens=-5, window_s=3.4)
    assert l.get("b").prefill_tps == before
    # the floor: enough kills to converge past 1.0 clamp exactly there
    for _ in range(40):
        l.record_overrun("b", prompt_tokens=10, window_s=60.0)  # bound 0.167
    assert l.get("b").prefill_tps == pytest.approx(1.0)
    l.close()


def test_kill_streak_escalates_and_resets_on_completion(tmp_path):
    """Storm fix 2 (storm-breaker): the live cancel storm fed itself - each
    watchdog kill re-dispatched the same rid onto an over-fast estimate and
    the next attempt died the same way, 502 and all. The streak counts
    consecutive kills with no completion between them: the FIRST kill is
    the gentle alpha step, a consecutive kill pulls fully onto the bound,
    and ANY completed request resets the streak - back off hard until a
    completion proves the machine healthy again."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32, seed_prefill_tps=1500.0)
    bound = 600 / 3.4
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)
    st = l.get("b")
    assert st.kill_streak == 1
    assert st.prefill_tps == pytest.approx(0.8 * 1500 + 0.2 * bound)
    # consecutive kill: full pull onto the bound
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)
    assert st.kill_streak == 2
    assert st.prefill_tps == pytest.approx(max(bound, 1.0))
    # a completion resets the streak: the next kill is gentle again
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32)
    assert st.kill_streak == 0
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)
    assert st.kill_streak == 1
    # nonsense kills never reach the streak logic
    l.record_overrun("b", prompt_tokens=0, window_s=3.4)
    l.record_overrun("b", prompt_tokens=600, window_s=0)
    assert st.kill_streak == 1
    # the streak survives a restart (it is persisted state, not a memory)
    l.close()
    l2 = Learner(str(tmp_path / "db.sqlite"))
    assert l2.get("b").kill_streak == 1
    l2.close()


def test_overrun_seeds_censored_bound_when_nothing_learned(tmp_path):
    """Storm hardening (residual-gap seal): the 0.4.1 pull-down gate
    (prefill_tps > 0) meant a backend that had NEVER learned a rate could
    not be corrected by kills at all - the router kept pricing its
    windows off the optimistic config seed, every retry died on the same
    window, and only a manual stats reset broke the loop (the live 0.4.1
    storm: prefill_tps == 0 on both boxes, 502s until the owner reset).
    At the escalation point - the 2nd consecutive kill with no completion
    between - an unlearned backend is now SEEDED with the censored bound:
    a measurement beats an unused prior. A single kill still must not
    seed (weak evidence - transient contention), and the seed consumes
    the first-observation slot so the config prior cannot re-enter on the
    next completion."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    bound = 600 / 3.4                          # ~= 176 tok/s
    # kill 1 on a cold box: weak evidence, the seed prior stays in charge
    l.record_overrun("cold", prompt_tokens=600, window_s=3.4)
    st = l.get("cold")
    assert st.kill_streak == 1
    assert st.prefill_tps == 0.0
    # kill 2 (consecutive): the escalation point seeds the censored bound
    l.record_overrun("cold", prompt_tokens=600, window_s=3.4)
    assert st.kill_streak == 2
    assert st.prefill_tps == pytest.approx(max(bound, 1.0))
    assert st.n_prefill_obs == 1               # slot spent: no re-seeding
    # the seed survives a restart like every other correction
    l.close()
    l2 = Learner(p)
    assert l2.get("cold").prefill_tps == pytest.approx(bound)
    assert l2.get("cold").n_prefill_obs == 1
    l2.close()


def test_seeded_bound_anchors_completions_not_the_config_seed(tmp_path):
    """The spent first-observation slot is what makes the seal hold: with
    n_prefill_obs left at 0, the next real completion would blend the
    seeded bound away with the OPTIMISTIC config seed (0.8 * seed + ...)
    and re-open the storm on the first success. Anchored on the bound,
    completions pull the estimate toward the measured rate - the censored
    number is a prior like any other, not a verdict."""
    l = Learner(str(tmp_path / "db.sqlite"))
    bound = 600 / 3.4
    l.record_overrun("cold", prompt_tokens=600, window_s=3.4)
    l.record_overrun("cold", prompt_tokens=600, window_s=3.4)   # seeds
    # real completion: 1500 uncached tokens in 1.5 s -> 1000 tok/s measured
    # (the config seed says 1500 - the blend must start from the bound)
    l.record_request("cold", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.5, decode_s=0.32, seed_prefill_tps=1500.0)
    st = l.get("cold")
    assert st.kill_streak == 0                 # completion: storm-breaker backs off
    assert st.prefill_tps == pytest.approx(0.8 * bound + 0.2 * 1000)
    assert st.prefill_tps < 1500               # the seed did NOT re-enter
    # further completions converge on the measured rate
    l.record_request("cold", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.5, decode_s=0.32)
    assert st.prefill_tps == pytest.approx(
        0.8 * (0.8 * bound + 0.2 * 1000) + 0.2 * 1000)
    l.close()


def test_token_ratio_learns_and_guards(tmp_path):
    """Storm fix 3: the proxy's chars/4 estimate undercounts structured
    prompts (JSON tool args, code) against the engine's real tokenizer, so
    the router prices the prefill window on less work than the engine sees.
    When the engine reports usage.prompt_tokens the proxy passes the ratio
    (reported / estimate) and the learner EWMA-tracks it; the first
    in-range hint sets the ratio outright. Out-of-range junk is ignored
    without consuming the observation slot."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    assert l.get("b").token_ratio == 1.0          # neutral until taught
    l.record_request("b", prompt_tokens=150, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, prompt_ratio=1.5)
    assert l.get("b").token_ratio == pytest.approx(1.5)
    assert l.get("b").n_ratio_obs == 1
    # later hints blend at alpha: 0.8 * 1.5 + 0.2 * 2.0 = 1.6
    l.record_request("b", prompt_tokens=200, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, prompt_ratio=2.0)
    assert l.get("b").token_ratio == pytest.approx(1.6)
    # out-of-range junk (broken usage reporting) ignored, slot preserved
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, prompt_ratio=0.1)
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, prompt_ratio=99.0)
    assert l.get("b").token_ratio == pytest.approx(1.6)
    assert l.get("b").n_ratio_obs == 2
    # boundaries teach: the range is inclusive
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, prompt_ratio=8.0)
    assert l.get("b").n_ratio_obs == 3            # 0.8*1.6 + 0.2*8.0 = 2.88
    assert l.get("b").token_ratio == pytest.approx(2.88)
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, prompt_ratio=None)
    assert l.get("b").n_ratio_obs == 3            # unreported: no hint
    l.close()
    l2 = Learner(p)
    assert l2.get("b").token_ratio == pytest.approx(2.88)
    assert l2.get("b").n_ratio_obs == 3
    l2.close()


def test_overrun_bound_scales_with_token_ratio(tmp_path):
    """The kill's bound is in ENGINE tokens; the prompt_tokens argument is
    the chars/4 estimate (the engine never answered, so its real count is
    unknowable). With a learned ratio the bound scales by it: the engine
    really had ratio * estimate tokens of work in the window."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32, seed_prefill_tps=1500.0)
    l.get("b").token_ratio = 2.0
    # 600 estimated tokens in a 3.4 s window: bound 176 raw, but the engine
    # had 1200 real tokens in the window -> bound 353 tok/s
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)
    bound = 600 * 2.0 / 3.4
    st = l.get("b")
    assert st.prefill_tps == pytest.approx(0.8 * 1500 + 0.2 * bound)
    # a zero ratio (NULL column via the defensive loader) must not zero
    # the bound - the neutral fallback keeps it at prompt / window
    l.record_request("c", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)       # 1500 tok/s
    l.get("c").token_ratio = 0.0
    l.record_overrun("c", prompt_tokens=600, window_s=3.4)
    # bound 176.5 (NOT 0): one gentle alpha step from 1500
    assert l.get("c").prefill_tps == pytest.approx(0.8 * 1500 + 0.2 * 600 / 3.4)
    l.close()

# ---------- 0.6.5: residual attribution (floor vs work bands) ----------

def test_attribution_bands_teach_the_right_belief(tmp_path):
    """0.6.5 three-band attribution, one sample per band. State: rate 2000
    (first observation), floor 0. The predicted work share s = (work/rate)
    / window decides which belief a sample may inform:
      s < 0.5    -> FLOOR evidence: residual (window - work_s) -> floor EWMA
      0.5..0.75  -> ambiguous: teach NOTHING (pre-0.6.5 contaminated path)
      s > 0.75   -> WORK evidence: rate <- EWMA(work / (window - floor))
    Both boundaries are silent by design."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # rate 2048 and binary-exact windows/works keep every share below exact
    # in floating point (work/2048 and /0.375, /0.5, /1.0 are dyadic)
    l.record_request("b", prompt_tokens=1024, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32)      # first obs: 2048 tok/s
    st = l.get("b")
    # FLOOR band: work 256 -> work_s 0.125, window 0.375 -> s = 1/3 < 0.5.
    # residual 0.25 teaches the floor; the rate is left ALONE.
    l.record_request("b", prompt_tokens=256, output_tokens=32,
                     prefill_s=0.375, decode_s=0.32)
    assert st.prefill_floor_s == pytest.approx(0.25)
    assert st.prefill_tps == pytest.approx(2048.0)
    assert st.n_floor_obs == 1 and st.n_prefill_obs == 1
    # boundaries are silent: s exactly 0.5 and exactly 0.75 teach nothing
    # (s = 0.5: work_s 0.25 over a 0.5 window; s = 0.75: work_s 0.375)
    l.record_request("b", prompt_tokens=512, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32)
    l.record_request("b", prompt_tokens=768, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32)
    assert st.prefill_tps == pytest.approx(2048.0)
    assert st.prefill_floor_s == pytest.approx(0.25)
    assert st.n_floor_obs == 1 and st.n_prefill_obs == 1
    # AMBIGUOUS band: work 640 -> work_s 0.3125, window 0.5 -> s = 0.625:
    # constrains neither parameter strongly enough - teach NOTHING.
    l.record_request("b", prompt_tokens=640, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32)
    assert st.prefill_tps == pytest.approx(2048.0)
    assert st.prefill_floor_s == pytest.approx(0.25)
    # WORK band: work 1792 -> work_s 0.875, window 1.0 -> s = 0.875 > 0.75.
    # rate <- EWMA(2048, 1792 / (1.0 - 0.25)) - net of the learned floor.
    l.record_request("b", prompt_tokens=1792, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)
    assert st.prefill_tps == pytest.approx(0.8 * 2048.0 + 0.2 * (1792 / 0.75))
    assert st.n_prefill_obs == 2 and st.n_floor_obs == 1   # per-metric slots
    l.close()


def test_contention_residual_teaches_nothing_and_frees_slots(tmp_path):
    """A floor-band residual above MAX_PLAUSIBLE_FLOOR_S is contention, not
    fixed cost: dropped, slots free (drop-don't-average discipline) - and
    the next honest floor sample still lands."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.2, decode_s=0.32)      # first obs: 2000
    # work 200 -> work_s 0.1; window 6.0 -> s = 0.017 < 0.5, but the
    # residual 5.9 s is contention-sized (> MAX_PLAUSIBLE_FLOOR_S = 5)
    l.record_request("b", prompt_tokens=200, output_tokens=32,
                     prefill_s=6.0, decode_s=0.32)
    st = l.get("b")
    assert st.prefill_floor_s == 0.0 and st.n_floor_obs == 0
    assert st.prefill_tps == pytest.approx(2000.0) and st.n_prefill_obs == 1
    # an honest floor sample right after still lands (slots were free)
    l.record_request("b", prompt_tokens=200, output_tokens=32,
                     prefill_s=0.3, decode_s=0.32)      # residual 0.2
    assert st.prefill_floor_s == pytest.approx(0.2)
    assert st.n_floor_obs == 1
    l.close()


def test_learned_floor_filters_cache_lies(tmp_path):
    """The learned floor doubles as the cache-lie filter: a work-band sample
    whose window is SHORTER than the learned floor cannot contain the
    claimed work (net_s <= 0) - contradictory evidence, teach nothing rather
    than a spike. (Replay: with 10% engine-cache-lie traffic these silenced
    samples are exactly what keeps the converged rate at 0.99x of truth.)"""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.2, decode_s=0.32)      # first obs: 2000
    # floor-band sample teaches floor 0.3 (work_s 0.2, window 0.5, s = 0.4)
    l.record_request("b", prompt_tokens=400, output_tokens=32,
                     prefill_s=0.5, decode_s=0.32)
    assert l.get("b").prefill_floor_s == pytest.approx(0.3)
    # the lie: 2000 "uncached" tokens in a 0.25 s window. work_s 1.0 ->
    # s = 4.0 > 0.75 (work band), but net = 0.25 - 0.3 < 0: the floor alone
    # exceeds the window -> silence.
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=0.25, decode_s=0.32)
    st = l.get("b")
    assert st.prefill_tps == pytest.approx(2000.0)      # rate untouched
    assert st.prefill_floor_s == pytest.approx(0.3)    # floor untouched
    assert st.n_prefill_obs == 1 and st.n_floor_obs == 1
    l.close()


def _replay(l, rng, n, sticky, f_true=0.25, r_true=6000.0):
    """Drive the REAL learner with synthetic ground truth: window = floor +
    work/rate + noise. `sticky` = fraction of sticky sessions. Sticky
    sessions reuse most of a 2000-6000 token prompt (150-600 uncached);
    fresh prompts are 2000-8000 with no cache."""
    for _ in range(n):
        if rng.random() < sticky:
            prompt = rng.randint(2000, 6000)
            work = rng.randint(150, 600)
            cached = prompt - work
        else:
            prompt = rng.randint(2000, 8000)
            work, cached = prompt, 0
        t = f_true + work / r_true + rng.gauss(0, 0.004)
        l.record_request("b", prompt_tokens=prompt, output_tokens=32,
                         prefill_s=max(t, 0.002), decode_s=0.32,
                         cached_tokens=cached)


def test_mixed_traffic_converges_to_truth(tmp_path):
    """0.6.5 acceptance (numerical replay of the real Learner): the
    product's target workload - ~95% sticky sessions, ~5% fresh prompts -
    must converge the (floor, rate) pair to truth (0.25 s / 6000 tok/s),
    from a cold start AND escaping a contaminated low-rate start."""
    import random
    for name, seed_rate in [("cold", None), ("contaminated", 800.0)]:
        l = Learner(str(tmp_path / f"{name}.sqlite"))
        if seed_rate is not None:
            st = l.get("b")                 # the pre-0.6.5 sticky-traffic
            st.prefill_tps = seed_rate      # illusion, as live prod had it
            st.n_prefill_obs = 1
        _replay(l, random.Random(7), 400, 0.95)
        st = l.get("b")
        assert 0.8 * 6000.0 <= st.prefill_tps <= 1.2 * 6000.0, \
            (name, st.prefill_tps)
        assert 0.75 * 0.25 <= st.prefill_floor_s <= 1.25 * 0.25, \
            (name, st.prefill_floor_s)
        l.close()


def test_pure_sticky_traffic_prices_sticky_accurately(tmp_path):
    """Identifiability limit, pinned: from sticky samples ALONE the pair
    (floor, rate) is not identifiable - only the curve f = t - w/r is - so
    the rate may freeze wherever it started while the floor slides along
    the curve. What MUST hold: sticky-session pricing (the dominant
    traffic) stays accurate and nothing diverges."""
    import random
    l = Learner(str(tmp_path / "db.sqlite"))
    st = l.get("b")
    st.prefill_tps = 800.0                  # frozen-low start
    st.n_prefill_obs = 1
    _replay(l, random.Random(11), 300, 1.0)
    # representative sticky session: 4000-token prompt, 8% uncached
    work, rem = 320, 0.08
    pred = st.prefill_floor_s + (4000 / st.prefill_tps) * rem
    true = 0.25 + work / 6000.0
    assert pred == pytest.approx(true, rel=0.15), (pred, true, st.prefill_tps)
    l.close()


def test_pure_fresh_traffic_keeps_floor_zero(tmp_path):
    """The mirror limit: fresh-only traffic carries no floor evidence (every
    window is mostly work) - the floor must stay exactly 0 and pricing stays
    the pre-0.6.5 formula (rate mildly conservative: the window overhead is
    charged to the rate, never to a phantom floor)."""
    import random
    l = Learner(str(tmp_path / "db.sqlite"))
    _replay(l, random.Random(13), 200, 0.0)
    st = l.get("b")
    assert st.prefill_floor_s == 0.0 and st.n_floor_obs == 0
    assert 0.6 * 6000.0 <= st.prefill_tps <= 1.0 * 6000.0, st.prefill_tps
    l.close()


def test_legacy_row_migrates_with_zero_floor(tmp_path):
    """0.6.5 migration: a 0.6.4 database (no floor columns) opens cleanly -
    the ALTERs add them defaulting to 0, the router's floor term vanishes
    and pricing is exactly the pre-0.6.5 formula until floor evidence
    lands. Existing learned values survive untouched; no legacy row is
    rewritten (floor starts at 0, never guessed)."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    for _ in range(3):
        l.record_request("b", prompt_tokens=1000, output_tokens=50,
                         prefill_s=0.4, decode_s=1.0)
    l.close()
    # simulate the 0.6.4 schema: drop the two columns 0.6.5 appends last
    raw = sqlite3.connect(p)
    raw.execute("ALTER TABLE stats DROP COLUMN prefill_floor_s")
    raw.execute("ALTER TABLE stats DROP COLUMN n_floor_obs")
    raw.commit()
    raw.close()
    l2 = Learner(p)
    st = l2.get("b")
    assert st.prefill_floor_s == 0.0 and st.n_floor_obs == 0
    assert st.n_samples == 3 and st.n_prefill_obs == 3
    assert st.decode_tps == pytest.approx(50.0)
    assert st.prefill_tps == pytest.approx(2500.0)      # 1000 tok / 0.4 s
    l2.close()


# ---------- 0.8.3: per-model cold priors ----------

def test_model_cold_priors_keyed_by_model(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_model_cold("b", "aaa", 20.0)
    assert l.model_cold_s("b", "aaa") == pytest.approx(20.0)
    # other models and other backends are independent
    assert l.model_cold_s("b", "bbb") == 0.0
    assert l.model_cold_s("other", "aaa") == 0.0
    # EWMA across samples of the same model
    l.record_model_cold("b", "aaa", 40.0)
    assert 20.0 < l.model_cold_s("b", "aaa") < 40.0


def test_model_cold_ignores_empty_model_and_junk(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    # empty model name, zero and negative durations: nothing recorded
    l.record_model_cold("b", "", 20.0)
    l.record_model_cold("b", "aaa", 0.0)
    l.record_model_cold("b", "aaa", -5.0)
    assert l.model_cold_s("b", "") == 0.0
    assert l.model_cold_s("b", "aaa") == 0.0


def test_record_request_attributes_cold_per_model(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=10, output_tokens=10,
                     prefill_s=0.01, decode_s=0.1, cold_load_s=80.0,
                     cold_model="aaa")
    # both the scalar (blended fallback) and the per-model prior take it
    assert l.get("b").cold_load_s == pytest.approx(80.0)
    assert l.model_cold_s("b", "aaa") == pytest.approx(80.0)
    # no cold_model (engine does not name it): scalar only, per-model untouched
    l.record_request("b", prompt_tokens=10, output_tokens=10,
                     prefill_s=0.01, decode_s=0.1, cold_load_s=40.0)
    assert l.model_cold_s("b", "aaa") == pytest.approx(80.0)


def test_record_load_attributes_per_model(tmp_path):
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_load("b", 30.0, model="aaa")
    assert l.get("b").cold_load_s == pytest.approx(30.0)
    assert l.model_cold_s("b", "aaa") == pytest.approx(30.0)
    l.record_load("b", 60.0)   # unnamed wake: scalar only
    assert l.model_cold_s("b", "aaa") == pytest.approx(30.0)


def test_model_cold_persists_across_restart(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_model_cold("b", "aaa", 25.0)
    l.record_model_cold("b", "bbb", 90.0)
    l.close()
    l2 = Learner(p)
    assert l2.model_cold_s("b", "aaa") == pytest.approx(25.0)
    assert l2.model_cold_s("b", "bbb") == pytest.approx(90.0)
    l2.close()


def test_reset_clears_model_cold(tmp_path):
    """Reset means reset: per-model priors go with the backend row."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_model_cold("b", "aaa", 25.0)
    l.record_model_cold("c", "aaa", 30.0)
    assert l.reset("b")
    assert l.model_cold_s("b", "aaa") == 0.0
    assert l.model_cold_s("c", "aaa") == pytest.approx(30.0)
    l.close()
    l2 = Learner(p)   # and it really left the DB
    assert l2.model_cold_s("b", "aaa") == 0.0
    l2.reset_all()
    assert l2.model_cold_s("c", "aaa") == 0.0
    l2.close()


# ---------- fleet audit 2027-01-01: depth-aware prefill pricing ----------

def test_depth_bucket_boundaries():
    """The bucket key is a pure function of the engine-scale token count -
    same boundaries on the write side (samples) and the read side (pricing),
    so the two can never drift apart. Boundaries are regime lines."""
    assert depth_bucket(0) == "<1024"
    assert depth_bucket(1023) == "<1024"
    assert depth_bucket(1024) == "1024-8191"
    assert depth_bucket(8191) == "1024-8191"
    assert depth_bucket(8192) == "8192-65535"
    assert depth_bucket(65535) == "8192-65535"
    assert depth_bucket(65536) == ">=65536"


def test_prefill_depth_read_fallbacks(tmp_path):
    """0.0 = nothing learned: callers fall back to the seed/default chain
    exactly as before. Unknown backend, unlearned backend, and an UNSEEN
    bucket on a learned backend all degrade to the pre-depth behavior -
    a depth never observed must not invent a correction."""
    l = Learner(str(tmp_path / "db.sqlite"))
    assert l.prefill_tps_for("nope", 5000) == 0.0        # unknown backend
    l.get("x")                                            # row exists, nothing learned
    assert l.prefill_tps_for("x", 5000) == 0.0            # prefill_tps <= 0
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)        # global 2000, bucket 1024-8191
    assert l.prefill_tps_for("b", 200000) == pytest.approx(2000.0)  # unseen >=65536 -> global
    assert l.prefill_tps_for("b", 500) == pytest.approx(2000.0)     # unseen <1024 -> global
    l.close()


def test_prefill_depth_shrinkage_math(tmp_path):
    """Thin bucket evidence shrinks toward the GLOBAL learned rate by
    w = n/(n+K); thick evidence converges to the bucket's own rate.
    Trace (alpha 0.2, no seeds):
      S1 shallow 2000 tok/s (2000 tok / 1.0s): FIRST observation -> global
         2000 face value; bucket 1024-8191 = 2000, n=1.
      S2 deep 10000 tok/s (20000 / 2.0s): attribution share 5.0 > 0.75 ->
         WORK, rate 10000 -> global 0.8*2000+0.2*10000 = 3600; bucket
         8192-65535 = 10000 face value, n=1.
      S3 deep again: global 0.8*3600+0.2*10000 = 4880; bucket stays 10000,
         n=2.
    Reads: shallow w = 1/9 -> (1/9)*2000 + (8/9)*4880 = 4560; deep w = 0.2
         -> 0.2*10000 + 0.8*4880 = 5904. Both sit BETWEEN their bucket
         rate and the global - and the deep read (n=2) is closer to its
         bucket rate than the global estimate is."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)          # 2000 tok/s
    l.record_request("b", prompt_tokens=20000, output_tokens=32,
                     prefill_s=2.0, decode_s=0.32)          # 10000 tok/s
    l.record_request("b", prompt_tokens=20000, output_tokens=32,
                     prefill_s=2.0, decode_s=0.32)          # 10000 tok/s again
    assert l.get("b").prefill_tps == pytest.approx(4880.0)
    assert l._prefill_depth[("b", "1024-8191")] == (pytest.approx(2000.0), 1)
    assert l._prefill_depth[("b", "8192-65535")] == (pytest.approx(10000.0), 2)
    w1 = 1.0 / (1.0 + DEPTH_SHRINK_K)
    w2 = 2.0 / (2.0 + DEPTH_SHRINK_K)
    read_shallow = l.prefill_tps_for("b", 2000)
    read_deep = l.prefill_tps_for("b", 20000)
    assert read_shallow == pytest.approx(w1 * 2000 + (1 - w1) * 4880)
    assert read_deep == pytest.approx(w2 * 10000 + (1 - w2) * 4880)
    assert read_shallow < read_deep                    # depths separate
    assert abs(read_shallow - 2000) < abs(4880 - 2000)   # both reads lean
    assert abs(read_deep - 10000) < abs(4880 - 10000)   # toward their bucket
    l.close()


def test_floor_evidence_feeds_no_bucket(tmp_path):
    """A sample that teaches the FLOOR and nothing about the rate must not
    teach any bucket rate either (the global rule, mirrored): its implied
    rate is an artifact of the fixed overhead, not of the machine at that
    depth. An unseen bucket stays unseen - the read side falls back to the
    global rate, which is the honest estimate for a depth never taught."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)          # global 2000
    # work_s = 500/2000 = 0.25; share 0.25 < 0.5 -> FLOOR evidence:
    # residual 1.0 - 0.25 = 0.75 <= 5.0 -> teach the floor, rate untouched.
    l.record_request("b", prompt_tokens=500, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)
    st = l.get("b")
    assert st.prefill_tps == pytest.approx(2000.0)        # rate untouched
    assert st.n_prefill_obs == 1                          # slot not consumed
    assert st.prefill_floor_s == pytest.approx(0.75)      # floor learned
    assert ("b", "<1024") not in l._prefill_depth         # no bucket from it
    assert l.prefill_tps_for("b", 500) == pytest.approx(2000.0)  # unseen -> global
    l.close()


def test_cache_heavy_sample_keys_bucket_by_work(tmp_path):
    """The bucket key is the rate's NUMERATOR - the uncached work the
    engine actually processed - never the full prompt. A 70k prompt with a
    68k cache hit ran at ~2k tokens of work: it teaches the 1024-8191
    bucket, and the >=65536 bucket stays unseen (read side falls back to
    the global rate)."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=70000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32, cached_tokens=68000)
    assert set(l._prefill_depth) == {("b", "1024-8191")}
    assert l._prefill_depth[("b", "1024-8191")] == (pytest.approx(2000.0), 1)
    assert l.prefill_tps_for("b", 70000) == pytest.approx(2000.0)  # unseen -> global
    l.close()


def test_censored_bound_feds_existing_bucket(tmp_path):
    """A watchdog kill bounds prefill speed at THIS depth from above, and
    the bucket follows the global censored rules: pull DOWN only (already
    below the bound -> silent), gentle alpha step on the first kill, FULL
    pull onto the bound at the escalation point. An UNSEEN bucket stays
    unseen even at the escalation point - seeding depth evidence from one
    kill would invent it; the read side falls back to the global rate,
    which is where the global path's own escalation prices unlearned boxes.
    Trace (ratio 1.0, bound = 40000/10.0 = 4000):
      S1 20000/2.0s -> global 10000, bucket 8192-65535 = 10000, n=1.
      K1 gentle: global 0.8*10000+0.2*4000 = 8800; bucket same, n=2.
      K2 streak 2: global max(4000,1) = 4000; bucket same, n=3.
      K3 bound 10000/1.0 = 10000 >= 4000 -> silent on both."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=20000, output_tokens=32,
                     prefill_s=2.0, decode_s=0.32)          # global 10000
    l.record_overrun("b", prompt_tokens=40000, window_s=10.0)   # streak 1
    assert l.get("b").prefill_tps == pytest.approx(8800.0)
    assert l._prefill_depth[("b", "8192-65535")] == (pytest.approx(8800.0), 2)
    l.record_overrun("b", prompt_tokens=40000, window_s=10.0)   # streak 2: full pull
    assert l.get("b").prefill_tps == pytest.approx(4000.0)
    assert l._prefill_depth[("b", "8192-65535")] == (pytest.approx(4000.0), 3)
    l.record_overrun("b", prompt_tokens=10000, window_s=1.0)    # bound 10000 >= 4000
    assert l.get("b").prefill_tps == pytest.approx(4000.0)      # silent: global
    assert l._prefill_depth[("b", "8192-65535")] == (pytest.approx(4000.0), 3)
    # unseen bucket: a single kill leaves everything untouched (no seed at
    # streak 1, no bucket invention); at the escalation point the GLOBAL
    # path seeds (censored measurement beats the unused prior) but the
    # bucket stays unseen and the read falls back to that global rate.
    l.record_overrun("c", prompt_tokens=40000, window_s=10.0)
    assert l.get("c").prefill_tps == 0.0
    assert ("c", "8192-65535") not in l._prefill_depth
    assert l.prefill_tps_for("c", 40000) == 0.0
    l.record_overrun("c", prompt_tokens=40000, window_s=10.0)
    assert l.get("c").prefill_tps == pytest.approx(4000.0)      # seeded bound
    assert ("c", "8192-65535") not in l._prefill_depth          # still unseen
    assert l.prefill_tps_for("c", 40000) == pytest.approx(4000.0)  # -> global
    l.close()


def test_mixed_depth_convergence(tmp_path):
    """Acceptance: interleaved traffic at two depths separates them. Shallow
    2000 tok/s (2000 tok / 1.0s) and deep 3000 tok/s (12000 / 4.0s), 20
    rounds each. Both depths stay work-dominated against the evolving
    global estimate (the 2-cycle it settles into keeps the work share
    above 0.75 at both depths), so every sample teaches its own rate and
    the floor stays 0. After 20 samples per bucket (w = 20/28) each read
    sits within ~13% of its bucket's true rate while the blended global
    (~2500) is ~44% away from both - the router prices the shallow prompt
    at the shallow rate and the deep prompt at the deep rate."""
    l = Learner(str(tmp_path / "db.sqlite"))
    for _ in range(20):
        l.record_request("b", prompt_tokens=2000, output_tokens=32,
                         prefill_s=1.0, decode_s=0.32)     # 2000 tok/s
        l.record_request("b", prompt_tokens=12000, output_tokens=32,
                         prefill_s=4.0, decode_s=0.32)     # 3000 tok/s
    st = l.get("b")
    assert st.prefill_floor_s == 0.0                       # work band held throughout
    assert l._prefill_depth[("b", "1024-8191")] == (pytest.approx(2000.0), 20)
    assert l._prefill_depth[("b", "8192-65535")] == (pytest.approx(3000.0), 20)
    assert 2400 < st.prefill_tps < 2600                    # global blends toward ~2500
    w = 20.0 / (20.0 + DEPTH_SHRINK_K)
    read_shallow = l.prefill_tps_for("b", 2000)
    read_deep = l.prefill_tps_for("b", 12000)
    assert read_shallow == pytest.approx(w * 2000 + (1 - w) * st.prefill_tps)
    assert read_deep == pytest.approx(w * 3000 + (1 - w) * st.prefill_tps)
    assert read_shallow < read_deep                        # depths separate
    assert abs(read_shallow - 2000) < 200                  # both reads within
    assert abs(read_deep - 3000) < 200                     # ~200 of their bucket
    assert abs(st.prefill_tps - 2000) > abs(read_shallow - 2000)   # ...while the
    assert abs(st.prefill_tps - 3000) > abs(read_deep - 3000)     # global is not
    l.close()


def test_prefill_depth_persistence_and_reset(tmp_path):
    """Buckets survive close/reopen (they are real evidence) and die with
    reset() - the manual stats door and the auto-reset path both forget
    them, so a re-learn starts clean exactly as the model_cold precedent."""
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)
    l.record_request("b", prompt_tokens=20000, output_tokens=32,
                     prefill_s=2.0, decode_s=0.32)
    l.close()
    l2 = Learner(p)
    assert l2._prefill_depth[("b", "1024-8191")] == (pytest.approx(2000.0), 1)
    assert l2._prefill_depth[("b", "8192-65535")] == (pytest.approx(10000.0), 1)
    w1 = 1.0 / (1.0 + DEPTH_SHRINK_K)
    assert l2.prefill_tps_for("b", 2000) == pytest.approx(
        w1 * 2000 + (1 - w1) * l2.get("b").prefill_tps)
    assert l2.reset("b")
    assert l2.prefill_tps_for("b", 2000) == 0.0            # row gone -> 0.0
    assert not [k for k in l2._prefill_depth if k[0] == "b"]
    l2.close()
    l3 = Learner(p)   # and it really left the DB
    assert not [k for k in l3._prefill_depth if k[0] == "b"]
    l3.close()


# ---------- seed-divergence warning (fleet audit 2027-01-01) ----------


def test_seed_divergence_one_event_per_episode(tmp_path):
    """End-to-end through record_request: a seed more than the threshold
    away from the observed rate warns EXACTLY once, even though every
    further observation lands in the same diverged regime (the latch).
    The event names the backend and both values - nothing else."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    # seed 10 tok/s against a box measuring ~20000: the first EWMA step
    # lands at 0.8*10 + 0.2*20000 = 4008 (400x) and warns immediately
    for _ in range(4):
        l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                         prefill_s=0.05, decode_s=0.32,
                         seed_prefill_tps=10.0)
    rows = ring.recent(10)
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "stats"
    assert row["backend"] == "b1"
    assert "prefill rate" in row["text"]
    assert "4008.0" in row["text"] and "seed 10.0" in row["text"]


def test_seed_divergence_rearms_when_gap_closes(tmp_path):
    """The latch re-arms only when the ratio drops back below the
    threshold: an operator who re-seeds to match reality (an audit
    case) silences the warning, and a NEW divergence afterwards warns
    again - one episode, one event, never a stream."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    assert len(ring) == 1                        # learned ~4008 vs seed 10
    # re-seed to the learned magnitude: ratio ~1 -> silent re-arm, and the
    # snapshot row stops carrying the divergence
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=4008.0)
    assert len(ring) == 1
    assert l.snapshot()["b1"]["seed_divergence"] == []
    # wrong seed again -> a fresh episode, a fresh event
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    assert len(ring) == 2


def test_seed_divergence_cold_load_metric(tmp_path):
    """The cold-load metric runs through the same latch, fed by
    record_load (the prober path): seed 20 s vs measured 300 s loads."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    # first step: 0.8*20 + 0.2*300 = 76 s -> 3.8x, over the 3x threshold
    l.record_load("b1", 300.0, seed_cold_load_s=20.0)
    assert len(ring) == 1
    assert "cold load" in ring.recent(1)[0]["text"]
    # second load: 120.8 s -> 6.04x, still diverged: latched, silent
    l.record_load("b1", 300.0, seed_cold_load_s=20.0)
    assert len(ring) == 1
    snap = l.snapshot()["b1"]["seed_divergence"]
    assert len(snap) == 1
    assert snap[0]["metric"] == "cold_load_s"
    assert snap[0]["learned"] == pytest.approx(120.8)
    assert snap[0]["seed"] == pytest.approx(20.0)
    assert snap[0]["ratio"] == pytest.approx(6.04)


def test_seed_divergence_knob_off_and_zero_guards(tmp_path):
    """ratio 0 disables the whole check; a zero seed (never seeded) or a
    zero learned value (nothing observed yet) has nothing to compare and
    must stay silent - an unseeded backend learning from scratch is the
    normal path, not a warning."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    l.seed_divergence_ratio = 0.0
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    assert len(ring) == 0
    assert l.snapshot()["b1"]["seed_divergence"] == []
    # knob back on, but seed 0 = never seeded: learned 4008 alone is not
    # a divergence
    l.seed_divergence_ratio = 3.0
    l.record_request("b2", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32)
    assert len(ring) == 0
    # learned 0 (prompt under the minimum sample size -> nothing taught)
    # against a big seed: still silent
    l.record_request("b3", prompt_tokens=64, output_tokens=10,
                     prefill_s=0.1, decode_s=0.1, seed_prefill_tps=20000.0)
    assert len(ring) == 0
    assert l.snapshot()["b3"]["prefill_tps"] == 0.0


def test_seed_divergence_bidirectional_and_reset_clears(tmp_path):
    """The ratio is bidirectional - a learned rate FAR BELOW the seed
    over-prices the box just as loudly - and both reset doors forget the
    latch, so a post-reset divergence warns as a fresh episode. With no
    events ring wired up the check stays silent instead of raising."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    l._check_divergence("b1", "prefill_tps", 100.0, 1000.0)   # 10x below
    assert len(ring) == 1
    l._check_divergence("b1", "prefill_tps", 400.0, 1000.0)   # 2.5x: re-arm
    assert len(ring) == 1
    l._check_divergence("b1", "prefill_tps", 100.0, 1000.0)   # fresh episode
    assert len(ring) == 2
    l.reset("b1")
    l._check_divergence("b1", "prefill_tps", 100.0, 1000.0)   # latch forgotten
    assert len(ring) == 3
    # reset_all() forgets every latch the same way
    l._check_divergence("b2", "cold_load_s", 500.0, 10.0)     # 50x
    l._check_divergence("b3", "cold_load_s", 500.0, 10.0)
    assert len(ring) == 5
    l.reset_all()
    l._check_divergence("b2", "cold_load_s", 500.0, 10.0)
    l._check_divergence("b3", "cold_load_s", 500.0, 10.0)
    assert len(ring) == 7
    l.close()
    l2 = Learner(str(tmp_path / "no-ring.sqlite"))            # events=None
    l2._check_divergence("b", "prefill_tps", 100.0, 1000.0)   # silent, no raise
    l2.close()


def test_reseed_corrected_seed_clears_latch_without_observations(tmp_path):
    """The motivating bug: the latch is edge-triggered on observations, but
    seed edits land on observation-free paths (admin PATCH, bench write, hot
    config reload) - and a DISABLED backend never generates an observation
    at all. An operator correcting the stale seed must pop the latch right
    there, without waiting for traffic the box may never get."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    assert len(ring) == 1                          # learned ~4008 vs seed 10
    assert l.snapshot()["b1"]["seed_divergence"]   # latched
    # the operator corrects the seed to the learned magnitude - and no
    # request ever arrives: reseed() alone must clear the latch
    l.reseed("b1", 4008.0, 0.0)
    assert len(ring) == 1                          # no new event
    assert l.snapshot()["b1"]["seed_divergence"] == []


def test_reseed_still_diverged_updates_detail_without_rewarning(tmp_path):
    """Re-seeding to ANOTHER diverged value keeps one episode: the latch
    detail updates for the dashboard, but the warning does not fire twice
    while the operator works the problem."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    assert len(ring) == 1
    # 4008 vs seed 100 = 40.08x: still diverged, still one episode
    l.reseed("b1", 100.0, 0.0)
    assert len(ring) == 1                          # no second warning
    snap = l.snapshot()["b1"]["seed_divergence"]
    assert len(snap) == 1
    assert snap[0]["metric"] == "prefill_tps"
    assert snap[0]["seed"] == pytest.approx(100.0)
    assert snap[0]["ratio"] == pytest.approx(40.08)


def test_reseed_zero_and_nonfinite_seeds_rearm(tmp_path):
    """A seed removed (0.0 = never seeded) or corrupt (non-finite) has
    nothing to compare against: the latch re-arms exactly like the
    observation path, and a NEW divergence afterwards warns as a fresh
    episode."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    assert len(ring) == 1
    # seed removed: nothing to compare -> silent re-arm
    l.reseed("b1", 0.0, 0.0)
    assert l.snapshot()["b1"]["seed_divergence"] == []
    assert len(ring) == 1
    # wrong seed again -> fresh episode, fresh event
    l.reseed("b1", 10.0, 0.0)
    assert len(ring) == 2
    assert len(l.snapshot()["b1"]["seed_divergence"]) == 1
    # non-finite seed (corrupt persisted state) re-arms the same way
    l.reseed("b1", float("inf"), 0.0)
    assert l.snapshot()["b1"]["seed_divergence"] == []
    assert len(ring) == 2
    l.close()


def test_reseed_unknown_backend_is_noop(tmp_path):
    """An unknown backend has no learned state - and a latch cannot exist
    without state (latches are born from observations). reseed() must not
    raise and must not create cache state for it (get() would setdefault)."""
    l = Learner(str(tmp_path / "db.sqlite"))
    ring = EventLog()
    l.events = ring
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    before = set(l._cache)
    l.reseed("nope", 100.0, 10.0)
    assert set(l._cache) == before
    assert "nope" not in l._cache
    assert len(ring) == 1                          # only the b1 episode
    l.close()
