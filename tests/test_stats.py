"""Learner (wp/stats.py): EWMA semantics, persistence, snapshot shape.

Contract:
  - first sample of a metric == the observed value (no dilution from 0),
    UNLESS a seed is supplied: the seed then acts as a prior pseudo-sample,
    so the first observation moves the estimate by alpha only
  - subsequent samples move the estimate by alpha toward the observation
  - everything survives a restart (SQLite)
"""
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
    # plausible samples afterwards move the estimate toward the truth
    l.record_request("b", prompt_tokens=1000, output_tokens=10,
                     prefill_s=0.5, decode_s=0.1)       # = 2000 tok/s
    p1 = l.get("b").prefill_tps
    assert 0.0 < p1 < 2000.0, f"estimate did not recover: {p1}"
    l.record_request("b", prompt_tokens=1000, output_tokens=10,
                     prefill_s=0.5, decode_s=0.1)
    assert l.get("b").prefill_tps > p1, "EWMA not converging toward observation"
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
                 "out_tokens_mean", "n_samples", "total_requests"):
        assert key in row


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