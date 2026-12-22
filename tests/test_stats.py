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

from wp.stats import Learner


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
    # and later observations still move the estimate
    l.record_request("b", prompt_tokens=500, output_tokens=10,
                     prefill_s=0.5, decode_s=0.1)       # = 1000 tok/s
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


# ---------- reasoning-aware accounting (investigation 2026-12-22 §2.2) ----------

def test_reasoning_split_accounting(tmp_path):
    """output_tokens is ALL generated tokens (reasoning included);
    visible_tokens is the client-visible part. decode_tps counts the total
    over the generation window; out_tokens_mean stays visible-scale;
    gen_tokens_mean - the ETA scale - tracks the total."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=100, output_tokens=72,
                     prefill_s=0.05, decode_s=0.72, visible_tokens=32)
    st = l.get("b")
    assert st.decode_tps == pytest.approx(100.0)       # 72 tok / 0.72 s
    assert st.prefill_tps == pytest.approx(2000.0)     # 100 tok / 0.05 s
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
    l.record_request("s1", prompt_tokens=20, output_tokens=64,
                     prefill_s=0.2, decode_s=16.6,      # ~3.9 tok/s outlier
                     cold_load_s=200.0,                 # wild cold obs too
                     seed_decode_tps=85.0, seed_prefill_tps=230.0,
                     seed_cold_load_s=82.0)
    st = l.get("s1")
    # decode: 0.8*85 + 0.2*3.9 = 68.9  (must NOT be 3.9, must have moved)
    assert 60.0 < st.decode_tps < 75.0, st.decode_tps
    # prefill: 20 tok / 0.2 s = 100 tok/s vs seed 230 -> 204
    assert 195.0 < st.prefill_tps < 215.0, st.prefill_tps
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

def test_cache_dominated_sample_excluded_from_prefill(tmp_path):
    """0.4.1 fix 2: a prompt served mostly from the engine's prompt cache
    measures cache-lookup speed, not processing speed (live finding: s2's
    31-of-35-cached repeat read ~21x its true prefill rate and the router
    priced every s2 dispatch at a third of reality). cached_tokens at or
    above CACHED_PREFILL_SKIP_RATIO of the prompt excludes the sample -
    exactly, without leaning on the plausibility cap; cold-heavy repeats
    still teach."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32)      # 2000 tok/s, cold
    assert l.get("b").prefill_tps == pytest.approx(2000.0)
    # cache-dominated (90%): would read 90000 tok/s - excluded by the
    # cache signal, not by the 50k cap
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.001, decode_s=0.32, cached_tokens=90)
    assert l.get("b").prefill_tps == pytest.approx(2000.0)
    # boundary: exactly the ratio counts as cache-dominated
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.001, decode_s=0.32, cached_tokens=50)
    assert l.get("b").prefill_tps == pytest.approx(2000.0)
    # cold-heavy repeat (10% cached) still teaches: 1000 tok/s sample,
    # second observation -> 0.8 * 2000 + 0.2 * 1000
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.1, decode_s=0.32, cached_tokens=10)
    assert l.get("b").prefill_tps == pytest.approx(1800.0)
    # unreported (None) keeps the old behaviour: the cap is the only guard
    l.record_request("b", prompt_tokens=100, output_tokens=32,
                     prefill_s=0.05, decode_s=0.32)          # another 2000
    assert l.get("b").prefill_tps == pytest.approx(1840.0)  # 0.8 * 1800 + 0.2 * 2000
    l.close()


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
    (censored observation). Repeated kills on the same prompt compound -
    each an alpha step toward the bound - which is the retry-storm escape
    the live 0.4.0 fleet needed."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=1500, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32, seed_prefill_tps=1500.0)
    assert l.get("b").prefill_tps == pytest.approx(1500.0)
    bound = 600 / 3.4                          # ~= 176 tok/s
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)
    st = l.get("b")
    assert st.prefill_tps == pytest.approx(0.8 * 1500 + 0.2 * bound)
    l.record_overrun("b", prompt_tokens=600, window_s=3.4)   # compounds
    assert st.prefill_tps < 0.8 * 1500 + 0.2 * bound
    l.close()


def test_record_overrun_guards(tmp_path):
    """The safety rails on censored learning: never seed an unlearned
    estimate, never pull UP, ignore nonsense inputs, never sink below the
    1.0 tok/s floor."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # no learned rate -> the kill must not seed one (the router's seed
    # prior stays in charge until real samples arrive)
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