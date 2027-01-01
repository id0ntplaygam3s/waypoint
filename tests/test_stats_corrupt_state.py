"""Corrupt / hand-edited SQLite state must not poison prefill pricing.

The Learner's writers can only ever store positive finite rates: the
prefill sample is gated on ``prefill_s > 0`` and ``work >=
MIN_PREFILL_SAMPLE_TOKENS``, and the config door rejects inf/nan seeds.
But this repo treats hand-edited or corrupted persisted state as a
first-class threat elsewhere (NULL->default coercion in the stats
loader, the ``token_ratio > 0`` guard at its use site, the finite check
at the config door). The depth-bucket read doors must apply the same
policy: a row whose rate is non-positive or non-finite is not evidence,
it is noise - drop it and fall through to the global/seed chain rather
than pricing from it.

Attack surface (adversarial pass over #70, 2027-01-01):
  - a negative ``tps_ewma`` with thick n flowed straight into
    ``prefill_tps_for`` -> the router priced the depth at a negative
    rate -> ``predicted_prefill_s`` negative -> deadline math inverted
  - a NULL/0 ``tps_ewma`` with thick n priced that depth at ~0 tok/s
    (the shrinkage blend dragged a healthy global 2000 down to ~276)
  - an ``inf`` ``tps_ewma`` - SQLite stores inf verbatim (NaN becomes
    NULL) - priced the depth as infinitely fast -> zero-second prefill
    prediction -> collapsed TTFT deadline
  - a hand-edited ``stats.prefill_tps`` (negative or inf) was returned
    verbatim: truthy, so the router used it instead of falling back to
    the seed chain
  - the divergence latch fired a warning at ratio inf when a corrupt
    learned value reached it
"""
import math

import pytest

from wp.events import EventLog
from wp.stats import Learner


def _corrupt_row(l: Learner, bid: str, bucket: str, tps, n: int) -> None:
    """Hand-edit one prefill_depth row behind the learner's back - the
    exact state a bad migration, a partial write or a curious operator
    can leave behind."""
    l.db.execute("INSERT OR REPLACE INTO prefill_depth "
                 "VALUES (?, ?, ?, ?, ?)", (bid, bucket, tps, n, 0.0))
    l.db.commit()


def _reopen(l: Learner, path: str) -> Learner:
    l.close()
    return Learner(path)


def test_negative_bucket_rate_is_not_evidence(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)          # global 2000
    _corrupt_row(l, "b", "8192-65535", -5000.0, 50)
    l = _reopen(l, p)
    # the corrupt row must be dropped at the door: the deep read falls
    # back to the healthy global rate, never the negative one
    assert l.prefill_tps_for("b", 20000) == pytest.approx(2000.0)


def test_null_or_zero_bucket_rate_treated_as_unseen(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)          # global 2000
    # "<1024" was never observed; "1024-8191" OVERWRITES the row the
    # healthy sample legitimately wrote - thick n on a 0/NULL rate must
    # not read as "confirmed at 0 tok/s"
    _corrupt_row(l, "b", "<1024", None, 50)
    _corrupt_row(l, "b", "1024-8191", 0.0, 50)
    l = _reopen(l, p)
    assert l.prefill_tps_for("b", 500) == pytest.approx(2000.0)
    assert l.prefill_tps_for("b", 4000) == pytest.approx(2000.0)


def test_infinite_bucket_rate_treated_as_unseen(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)          # global 2000
    _corrupt_row(l, "b", ">=65536", float("inf"), 50)
    l = _reopen(l, p)
    assert l.prefill_tps_for("b", 100000) == pytest.approx(2000.0)
    assert math.isfinite(l.prefill_tps_for("b", 100000))


def test_corrupt_global_prefill_sends_caller_to_seed_chain(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)
    # hand-edit the stats row itself (negative OR infinite): the read
    # door must answer 0.0 so callers fall back to the seed chain
    for poison in (-5000.0, float("inf")):
        l.db.execute("UPDATE stats SET prefill_tps = ? "
                     "WHERE backend_id = 'b'", (poison,))
        l.db.commit()
        l2 = _reopen(l, p)
        assert l2.prefill_tps_for("b", 2000) == 0.0, poison
        l = l2
    l.close()


def test_corrupt_bucket_in_memory_map_gated_at_use(tmp_path):
    """The loader door drops corrupt rows, but a map poked at runtime
    (or a future write-side bug) must not slip past the use site."""
    l = Learner(str(tmp_path / "db.sqlite"))
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)          # global 2000
    l._prefill_depth[("b", "8192-65535")] = (-5000.0, 50)
    assert l.prefill_tps_for("b", 20000) == pytest.approx(2000.0)
    l._prefill_depth[("b", "8192-65535")] = (float("inf"), 50)
    assert l.prefill_tps_for("b", 20000) == pytest.approx(2000.0)
    l.close()


def test_corrupt_row_self_heals_on_next_observation(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    _corrupt_row(l, "b", "8192-65535", -5000.0, 50)
    l = _reopen(l, p)
    # dropped at the door -> the bucket starts clean; one healthy deep
    # sample re-prices it from the observation, not from the poison
    l.record_request("b", prompt_tokens=20000, output_tokens=32,
                     prefill_s=20.0, decode_s=0.32)         # deep rate 1000
    assert l.prefill_tps_for("b", 20000) == pytest.approx(1000.0)
    l.close()


def test_divergence_silent_on_infinite_learned(tmp_path):
    p = str(tmp_path / "db.sqlite")
    l = Learner(p)
    ring = EventLog()
    l.events = ring
    # a corrupt learned value (hand-edited stats row, or an inf that
    # slipped an EWMA update) must not fire a warning at ratio inf
    l.record_load("b", float("inf"), seed_cold_load_s=10.0)
    assert len(ring) == 0
    assert l.snapshot()["b"]["seed_divergence"] == []
    # and a negative learned value stays silent too (the pre-existing
    # learned > 0 gate - regression pin)
    l._check_divergence("b", "prefill_tps", -5000.0, 100.0)
    assert l.snapshot()["b"]["seed_divergence"] == []
    l.close()


def test_healthy_buckets_unaffected_by_corrupt_doors(tmp_path):
    """The doors reject noise, not signal: the fleet-audit feed shape
    (deep evidence first, then shallow - the router test's trace) still
    shrinks toward the global rate exactly as specified."""
    l = Learner(str(tmp_path / "db.sqlite"))
    # D1: first observation -> global 1000, deep bucket (1000, 1)
    l.record_request("b", prompt_tokens=20000, output_tokens=32,
                     prefill_s=20.0, decode_s=0.32)
    # D2: share 1.0 -> WORK, rate 1000, global stays, deep bucket n=2
    l.record_request("b", prompt_tokens=20000, output_tokens=32,
                     prefill_s=20.0, decode_s=0.32)
    # S1: share 10.0 -> WORK, rate 10000, global 2800, shallow n=1
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=0.2, decode_s=0.32)
    # S2: share ~3.6 -> WORK, rate 10000, global 4240, shallow n=2
    l.record_request("b", prompt_tokens=2000, output_tokens=32,
                     prefill_s=0.2, decode_s=0.32)
    g = l.get("b").prefill_tps
    assert g == pytest.approx(4240.0)
    # deep: w = 2/10 -> 0.2*1000 + 0.8*4240; shallow: w = 2/10 likewise
    assert l.prefill_tps_for("b", 20000) == pytest.approx(
        0.2 * 1000.0 + 0.8 * g)
    assert l.prefill_tps_for("b", 2000) == pytest.approx(
        0.2 * 10000.0 + 0.8 * g)
    l.close()