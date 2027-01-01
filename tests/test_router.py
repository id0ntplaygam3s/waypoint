"""Router (wp/router.py): ETA scoring, capability filter, dispatch queue,
anti-starvation aging, cancellation.

Scoring tests are pure arithmetic against known simulated hardware (the
mission's core scenario: a waiting slot on the fast box can beat starting
on the slow one). Dispatch-queue tests use real asyncio tasks.
"""
import asyncio
import time

import pytest

from conftest import mk_job, mk_router, mk_state
from wp.backends import InFlightHandle, State, needs_swap
from wp.router import INF, QueueShed
from wp.stats import LEN_WINDOW_N


def _loaded(st):
    st.state = State.ONLINE_LOADED
    return st


# ---------- capability filter ----------

def test_filter_tools(tmp_path):
    states = {"a": _loaded(mk_state("a", tools=False, seed_decode_tps=1000)),
              "b": _loaded(mk_state("b", tools=True, seed_decode_tps=10))}
    r = mk_router(states, tmp_path)
    br = r._backend_eta(states["a"], mk_job("j", needs_tools=True))
    assert br.total == INF and "tool" in br.reason
    assert r.best_backend(mk_job("j", needs_tools=True)).backend_id == "b"


def test_filter_vision(tmp_path):
    states = {"a": _loaded(mk_state("a", vision=False)),
              "b": _loaded(mk_state("b", vision=True))}
    r = mk_router(states, tmp_path)
    assert r._backend_eta(states["a"], mk_job("j", needs_vision=True)).total == INF
    assert r.best_backend(mk_job("j", needs_vision=True)).backend_id == "b"


def test_manual_beats_detected_auto_fills(tmp_path):
    """0.3.5 priority: manual > detected > default.

    mk_state builds the backend programmatically (untracked), so
    is_manual() falls back to 'differs from default': vision=False is the
    default => AUTO, and the engine's report fills it in; max_context=1000
    differs from the default => MANUAL, and detection never overrides it.
    Pinning a field explicitly makes detection lose to it."""
    st = _loaded(mk_state("a", vision=False, max_context=1000))
    st.detected = {"vision": True, "max_context": 500}
    r = mk_router({"a": st}, tmp_path)
    # auto vision: the engine's report fills the gap
    assert r._backend_eta(st, mk_job("j", needs_vision=True)).total < INF
    # manual max_context (1000 != default 0): detected 500 must NOT win,
    # so 2000 tokens stay excluded and 500 tokens still fit
    assert r._backend_eta(st, mk_job("j2", input_tokens=2000)).total == INF
    assert r._backend_eta(st, mk_job("j3", input_tokens=500)).total < INF
    # ...but pin vision manually and the report loses to the pin
    st.backend.set_manual("vision", False)
    assert r._backend_eta(st, mk_job("j4", needs_vision=True)).total == INF


def test_filter_model_and_context(tmp_path):
    states = {"a": _loaded(mk_state("a", models=["m1"], max_context=1000))}
    r = mk_router(states, tmp_path)
    assert r._backend_eta(states["a"], mk_job("j", model="m2")).total == INF
    assert r._backend_eta(states["a"], mk_job("j", input_tokens=2000)).total == INF
    assert r.best_backend(mk_job("j", model="m2")) is None


def test_context_gate_scales_by_learned_ratio(tmp_path):
    """0.6.9: the window gate compares the prompt against the engine's
    window - and the chars/4 estimate undercounts on structured prompts,
    so the learned token_ratio (the correction the prefill ETA uses) now
    guards the window too. A 600-token estimate at ratio 2.0 is 1200 real
    tokens: it does not fit a 1000-token window."""
    st = _loaded(mk_state("a", max_context=1000))
    r = mk_router({"a": st}, tmp_path)
    job = mk_job("j", input_tokens=600)
    assert r._backend_eta(st, job).total < INF        # neutral ratio: fits
    r.learner.get("a").token_ratio = 2.0
    br = r._backend_eta(st, job)
    assert br.total == INF and br.reason == "context too large"
    # a zero ratio (NULL column via the defensive loader) falls back to
    # neutral, exactly like the prefill scaling
    r.learner.get("a").token_ratio = 0.0
    assert r._backend_eta(st, job).total < INF


def test_context_gate_ignores_cap_overflow(tmp_path):
    """0.8.1: the client's max_tokens no longer gates. Prompt + cap over
    the window is not a refusal - the engine truncates generation at the
    limit (finish_reason=length), the same native behaviour a cap AT the
    window always had - and the learned ratio over-prices prose-heavy
    prompts, so the old cap term 503'd requests the engine answered with
    room to spare. The prompt alone decides: est over the window still
    refuses (the engine would silently drop the oldest tokens)."""
    st = _loaded(mk_state("a", max_context=1000))
    r = mk_router({"a": st}, tmp_path)
    # 900 + 200 > 1000: the cap overflows - routes, engine truncates
    assert r._backend_eta(st, mk_job("j", input_tokens=900,
                                     gen_cap=200)).total < INF
    # 900 + 100 fits - unchanged
    assert r._backend_eta(st, mk_job("j2", input_tokens=900,
                                     gen_cap=100)).total < INF
    # cap >= window: ignored, the prompt alone decides - unchanged
    assert r._backend_eta(st, mk_job("j3", input_tokens=900,
                                     gen_cap=5000)).total < INF
    # prompt ALONE over the window: still refused (context shift)
    br = r._backend_eta(st, mk_job("j5", input_tokens=1200))
    assert br.total == INF and br.reason == "context too large"
    # no cap: a long prediction does not exclude the box - unchanged
    assert r._backend_eta(st, mk_job("j4", input_tokens=900,
                                     out=5000)).total < INF


def test_filter_offline_disabled_avoided(tmp_path):
    st = mk_state("a")
    st.state = State.OFFLINE
    r = mk_router({"a": st}, tmp_path)
    assert r._backend_eta(st, mk_job("j")).total == INF
    st.state = State.ONLINE_LOADED
    st.backend.enabled = False
    assert r._backend_eta(st, mk_job("j")).total == INF
    st.backend.enabled = True
    job = mk_job("j")
    job.avoid = {"a"}
    assert "avoid" in r._backend_eta(st, job).reason


# ---------- ETA arithmetic ----------

def test_cold_load_charged_to_idle_backend(tmp_path):
    states = {"warm": _loaded(mk_state("warm", seed_decode_tps=100)),
              "cold": mk_state("cold", seed_decode_tps=100, seed_cold_load_s=75)}
    states["cold"].state = State.ONLINE_IDLE
    r = mk_router(states, tmp_path)
    br_warm = r._backend_eta(states["warm"], mk_job("j", out=200))
    br_cold = r._backend_eta(states["cold"], mk_job("j", out=200))
    assert br_cold.load_wait == pytest.approx(75)
    assert br_cold.total > br_warm.total


# ---------- model residency (0.8.3) ----------

def test_model_swap_charged_as_cold(tmp_path):
    """A loaded engine resident on a DIFFERENT model than the request's
    wire id is priced as a cold load: the engine must evict and reload
    before the first token."""
    st = _loaded(mk_state("a", seed_decode_tps=100, seed_cold_load_s=75))
    st.residency_known = True
    st.loaded_model = "other-model"          # wire id differs from job's "m"
    r = mk_router({"a": st}, tmp_path)
    br = r._backend_eta(st, mk_job("j", out=200))
    assert br.load_wait == pytest.approx(75)  # seed as the fallback prior
    assert br.model_swap
    assert "model swap" in br.reason
    # same model resident: warm, no charge
    st.loaded_model = "m"
    br2 = r._backend_eta(st, mk_job("j2", out=200))
    assert br2.load_wait == 0.0 and not br2.model_swap
    # engine without load-state reporting: never swap-priced (conservative)
    st.loaded_model = "other-model"
    st.residency_known = False
    br3 = r._backend_eta(st, mk_job("j3", out=200))
    assert br3.load_wait == 0.0 and not br3.model_swap


def test_model_swap_uses_per_model_prior(tmp_path):
    """Pricing order for the swap charge: per-model learned prior beats
    the backend scalar, which beats the user seed."""
    st = _loaded(mk_state("a", seed_decode_tps=100, seed_cold_load_s=75))
    st.residency_known = True
    st.loaded_model = "other-model"
    r = mk_router({"a": st}, tmp_path)
    r.learner.record_load("a", 40.0)              # scalar -> 40 (first sample)
    assert r._backend_eta(st, mk_job("j", out=200)).load_wait == pytest.approx(40.0)
    r.learner.record_model_cold("a", "m", 20.0)   # per-model prior -> 20
    assert r._backend_eta(st, mk_job("j", out=200)).load_wait == pytest.approx(20.0)


def test_needs_swap_compares_wire_ids():
    """The serves map renames client -> wire; residency compares WIRE ids
    (the live fleet's engines name the same model differently)."""
    st = mk_state("a", models=["client-name"], serves={"client-name": "wire-id"})
    st.residency_known = True
    st.loaded_model = "wire-id"
    assert not needs_swap(st, "client-name")     # same model, renamed
    st.loaded_model = "other"
    assert needs_swap(st, "client-name")
    # model the serves map does not know: compared against itself, so any
    # different resident model is a swap
    st.loaded_model = "whatever"
    assert needs_swap(st, "client-name")
    # no request model: never a swap
    assert not needs_swap(st, "")


def test_mission_scenario_fast_cold_beats_slow_warm_on_long_jobs(tmp_path):
    """The core rule: waiting out a cold load is worth it for long generations,
    not for short ones. Numbers mirror the real cluster (pc 270 tps / 75 s load
    vs s2 35 tps warm)."""
    states = {"pc": _loaded(mk_state("pc", seed_decode_tps=270, seed_cold_load_s=75)),
              "s2": mk_state("s2", seed_decode_tps=35)}
    states["pc"].state = State.ONLINE_IDLE
    states["s2"].state = State.ONLINE_LOADED
    r = mk_router(states, tmp_path)
    # short job (200 tok): warm slow box wins
    assert r.best_backend(mk_job("j", out=200)).backend_id == "s2"
    # long job (4000 tok): cold load amortises, fast box wins
    #   pc: 75 + 4000/270 = 89.8 s   vs   s2: 4000/35 = 114.3 s
    assert r.best_backend(mk_job("j", out=4000)).backend_id == "pc"


def test_queue_residue_priced(tmp_path):
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=300))
    a.active.append(InFlightHandle(rid="busy", dispatched_at=time.time() - 10,
                                   eta_total_s=20.0))     # ~10 s left
    b = _loaded(mk_state("b", seed_decode_tps=100))
    r = mk_router({"a": a, "b": b}, tmp_path)
    br = r._backend_eta(a, mk_job("j", out=100))
    assert br.queue_wait == pytest.approx(10.0, abs=0.5)
    # done handles must not count
    a.active[0].done = True
    br2 = r._backend_eta(a, mk_job("j", out=100))
    assert br2.queue_wait == 0.0


def test_sticky_cache_discount(tmp_path):
    st = _loaded(mk_state("a", seed_prefill_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    job = mk_job("j", out=10)
    job.input_tokens = 4000                       # 4 s of prefill at 1000 tps
    job.session_key = "s1"
    br_plain = r._backend_eta(st, job)
    assert br_plain.prefill == pytest.approx(4.0)
    assert br_plain.cache_discount == 0.0
    job.sticky_preferred = "a"                    # prompt cache hit
    br_hit = r._backend_eta(st, job)
    # breakdown stays honest: full prefill time + the seconds it saves
    assert br_hit.prefill == pytest.approx(4.0)
    assert br_hit.cache_discount == pytest.approx(4.0 * (1 - r.cache_hit_factor))
    # Regression (0.3.4): the saving is subtracted exactly ONCE. The old
    # code scaled prefill by hit_factor AND subtracted the discount,
    # crediting 1.7x the prefill and driving totals negative on big prompts.
    assert br_plain.total - br_hit.total == pytest.approx(br_hit.cache_discount)
    assert br_hit.total > 0


def test_floor_priced_on_top_of_work_not_discounted(tmp_path):
    """0.6.5: prefill_tps is learned NET of the fixed per-request floor, so
    the router re-adds it: br.prefill = floor + work/rate stays the FULL
    undiscounted prefill (the 0.4.3 watchdog invariant - the TTFT deadline
    faces floor + work) and the sticky discount applies to the WORK term
    only: a cache hit never saves the fixed cost the engine pays on every
    request. Discounting the floor too would double-credit it (the rate
    already prices it). floor = 0 reproduces the pre-0.6.5 formula exactly
    (the tests above)."""
    st = _loaded(mk_state("a", seed_prefill_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    r.learner.get("a").prefill_floor_s = 0.5        # learned floor
    job = mk_job("j", out=10)
    job.input_tokens = 4000                         # 4 s of work at 1000 tps
    br = r._backend_eta(st, job)
    assert br.prefill == pytest.approx(4.5)         # floor + work, FULL
    assert br.cache_discount == 0.0
    job.session_key = "s1"
    job.sticky_preferred = "a"
    br_hit = r._backend_eta(st, job)
    # the saving is on the WORK term only: 4.0 * 0.85, NOT 4.5 * 0.85
    assert br_hit.cache_discount == pytest.approx(4.0 * (1 - r.cache_hit_factor))
    assert br_hit.prefill == pytest.approx(4.5), "watchdog faces full prefill"
    # the saving is subtracted exactly once (the 0.3.4 discipline): the
    # total gap is the work-only discount, floor never leaves the estimate
    assert br.total - br_hit.total == pytest.approx(br_hit.cache_discount)
    assert br_hit.total > 0


def _feed_cache_evidence(r, bid, n, cached):
    """n evidenced completions on bid with the engine reporting `cached` of
    a 4000-token prompt. Rates match the seeds (prefill 1000 tps, decode
    1000 tps) so the ETA components other than the cache credit stay put."""
    for _ in range(n):
        r.learner.record_request(bid, prompt_tokens=4000, output_tokens=10,
                                 prefill_s=4.0, decode_s=0.01,
                                 cached_tokens=cached)


def test_cache_evidence_reduces_sticky_eta(tmp_path):
    """0.5.0 workstream A: confirmed HIT evidence must earn a LARGER sticky
    credit than the static inference. 20 full-hit observations drive the
    learned remainder to the floor (0.05 = max 95% credit) instead of the
    static 0.15 - and the breakdown keeps pricing the FULL prefill (the
    0.4.3 watchdog invariant: br.prefill is what the TTFT deadline faces)."""
    st = _loaded(mk_state("a", seed_prefill_tps=1000, seed_decode_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    _feed_cache_evidence(r, "a", 20, cached=4000)
    job = mk_job("j", out=10)
    job.input_tokens = 4000
    job.session_key = "s1"
    job.sticky_preferred = "a"
    br = r._backend_eta(st, job)
    static_discount = 4.0 * (1 - r.cache_hit_factor)      # 3.4 s
    # learned: w = 20/28 shrinks the 0.0 EWMA toward 0.15 -> 0.043, floored
    # at MIN_PREFILL_REMAINDER = 0.05 -> discount 4.0 * 0.95 = 3.8 s
    assert br.cache_discount == pytest.approx(4.0 * 0.95)
    assert br.cache_discount > static_discount
    assert br.prefill == pytest.approx(4.0), "breakdown must keep full prefill"


def test_cache_evidence_misses_withhold_credit(tmp_path):
    """0.5.0 workstream A: confirmed MISS evidence must earn LESS credit
    than the static inference - the telemetry overrides the guess in both
    directions. 20 misses (remainder 1.0 each) shrink toward 1.0: the
    discount collapses but never goes negative, and the total never drops
    below the undiscounted prefill."""
    st = _loaded(mk_state("a", seed_prefill_tps=1000, seed_decode_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    _feed_cache_evidence(r, "a", 20, cached=0)
    job = mk_job("j", out=10)
    job.input_tokens = 4000
    job.session_key = "s1"
    job.sticky_preferred = "a"
    br = r._backend_eta(st, job)
    static_discount = 4.0 * (1 - r.cache_hit_factor)      # 3.4 s
    # learned: w = 20/28 of remainder 1.0 + 8/28 of 0.15 -> 0.757
    assert br.cache_discount == pytest.approx(4.0 * (1 - 0.757142857),
                                              abs=0.01)
    assert br.cache_discount < static_discount
    assert br.cache_discount >= 0.0
    assert br.prefill == pytest.approx(4.0)


def test_cache_evidence_non_sticky_gets_no_discount(tmp_path):
    """0.5.0 workstream A: stickiness is still the TRIGGER - evidence about
    a backend earns credit only for a request the router actually expects
    to repeat on that box. A session request landing elsewhere (or not
    sticky-preferred) prices the full prefill no matter what the telemetry
    says about the other backend."""
    st = _loaded(mk_state("a", seed_prefill_tps=1000, seed_decode_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    _feed_cache_evidence(r, "a", 20, cached=4000)
    job = mk_job("j", out=10)
    job.input_tokens = 4000
    job.session_key = "s1"                                # session, but...
    br = r._backend_eta(st, job)                          # ...not sticky to a
    assert br.cache_discount == 0.0                       # -> no credit
    job.sticky_preferred = "other-box"                    # sticky elsewhere
    br2 = r._backend_eta(st, job)
    assert br2.cache_discount == 0.0


async def test_sticky_ttft_faces_full_prefill_even_on_assumed_hit(tmp_path):
    """Regression (0.4.3 sticky stall): the sticky cache discount is a
    routing optimisation, NOT a promise. The engine may have evicted the
    prefix, the next prompt may share nothing with the last one, or a
    killed partial prefill may never have been cached - every one of those
    turns an ASSUMED hit into a real miss. Pricing the watchdog on the
    assumed hit (the old post-cache 0.6 s window for a 4 s prefill) killed
    healthy long prefills whenever the cache let us down, and the retry
    storm never healed because the killed prefill never got cached either.
    A cache hit can only bring the first token EARLIER, never later, so
    the deadline must face the FULL prefill - with or without stickiness."""
    a = _loaded(mk_state("a", slots=2, seed_prefill_tps=1000,
                         seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)

    def job(sticky: bool):
        j = mk_job("js" if sticky else "jn", out=10)
        j.input_tokens = 4000                     # 4 s of prefill at 1000 tps
        j.session_key = "s"
        if sticky:
            j.sticky_preferred = "a"
        return j

    # assumed cache hit: the window still faces the full 4 s prefill
    bid, _, h_hit, _ = await r.submit(job(True))
    assert bid == "a"
    assert h_hit.first_token_expected_at - h_hit.dispatched_at == pytest.approx(
        4.0, abs=0.1)
    # ...but the routing ETA keeps the discount: an honest estimate of what
    # a hit is expected to save, never a kill threshold
    assert h_hit.eta_total_s == pytest.approx(4.0 + 0.01 - 4.0 * 0.85, abs=0.05)

    # non-sticky dispatch: unchanged - the window always faced the full
    # prefill, hit or not (this is the invariant the fix restores)
    bid, _, h_plain, _ = await r.submit(job(False))
    assert bid == "a"
    assert h_plain.first_token_expected_at - h_plain.dispatched_at == \
        pytest.approx(4.0, abs=0.1)


# ---------- 0.5.0 routing-safety regressions ----------
# The ETA re-pricing (cache-evidence credit, robust length window, tiny-sample
# prefill hardening) must change only the PRICE of a request, never the RULES:
# capability filters, cold-load and queue accounting, stickiness, anti-
# starvation and slow-box eligibility are untouched. Eight deterministic
# checks, one per safety property, against pure arithmetic on known hardware.

def test_safety_cached_request_gets_reduced_estimate(tmp_path):
    """A request the router expects to repeat on a box with CONFIRMED cache
    hits must get a strictly lower ETA than the same request without the
    credit - and the reduction is exactly the discount that was granted (the
    breakdown stays honest: full prefill priced, saving subtracted once)."""
    st = _loaded(mk_state("a", seed_prefill_tps=1000, seed_decode_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    _feed_cache_evidence(r, "a", 20, cached=4000)      # confirmed hits

    def job(sticky):
        j = mk_job("j", out=10)
        j.input_tokens = 4000                          # 4 s of prefill
        j.session_key = "s1"
        if sticky:
            j.sticky_preferred = "a"
        return j

    br_plain = r._backend_eta(st, job(False))
    br_cached = r._backend_eta(st, job(True))
    assert br_cached.total < br_plain.total
    assert br_plain.total - br_cached.total == pytest.approx(br_cached.cache_discount)
    assert br_cached.cache_discount > 0


def test_safety_unverified_gets_no_aggressive_credit(tmp_path):
    """Unknown is not a hit. A backend with NO cache telemetry earns only the
    static inference; a backend with confirmed MISSES earns LESS than the
    static inference. The learned credit may only exceed the guess where the
    engine's own reports justify it."""
    r = mk_router({"miss": _loaded(mk_state("miss", seed_prefill_tps=1000,
                                            seed_decode_tps=1000)),
                   "unk": _loaded(mk_state("unk", seed_prefill_tps=1000,
                                           seed_decode_tps=1000))},
                  tmp_path)
    _feed_cache_evidence(r, "miss", 20, cached=0)      # confirmed misses
    static = 4.0 * (1 - r.cache_hit_factor)

    def job(bid):
        j = mk_job("j", out=10)
        j.input_tokens = 4000
        j.session_key = "s1"
        j.sticky_preferred = bid
        return j

    br_miss = r._backend_eta(r.states["miss"], job("miss"))
    br_unk = r._backend_eta(r.states["unk"], job("unk"))
    assert br_unk.cache_discount == pytest.approx(static)   # unknown == guess
    assert br_miss.cache_discount < static                  # misses < guess
    assert br_miss.cache_discount >= 0.0


def test_safety_short_workload_cheaper_than_old_fleet_mean(tmp_path):
    """The live overpricing driver, at the routing layer: a workload whose
    real median is ~770 but which saw a few 2,300+ outliers. The old EWMA
    fleet mean priced every decode at the contaminated figure; the robust
    window median prices the workload. Same hardware, same job - the new
    estimate is strictly cheaper."""
    st = _loaded(mk_state("a", seed_prefill_tps=2000, seed_decode_tps=100))
    r = mk_router({"a": st}, tmp_path)
    l = r.learner
    for i in range(20):
        out = 750 + (i % 5) * 10
        l.record_request("a", prompt_tokens=400, output_tokens=out,
                         prefill_s=0.2, decode_s=out / 100.0)
    for out in (2300, 2450, 2600):
        l.record_request("a", prompt_tokens=400, output_tokens=out,
                         prefill_s=0.2, decode_s=out / 100.0)
    old_pred = l.get("a").gen_tokens_mean             # contaminated EWMA
    new_pred = l.gen_len_estimate("a", fallback=400)  # robust window median
    assert old_pred > 1200, "test premise: the EWMA got dragged up"
    assert new_pred < 800, "the robust estimate tracks the workload"
    j_old = mk_job("old", out=old_pred)
    j_old.input_tokens = 400
    j_new = mk_job("new", out=new_pred)
    j_new.input_tokens = 400
    br_old = r._backend_eta(st, j_old)
    br_new = r._backend_eta(st, j_new)
    assert br_new.total < br_old.total


def test_safety_long_workload_not_underpriced(tmp_path):
    """The mirror risk: a genuinely LONG workload must not be collapsed
    toward the configured default by the robust estimator. A full ring of
    ~2000-token completions predicts ~2000 - the median speaks for itself -
    and the decode is priced at the workload, not at 400."""
    st = _loaded(mk_state("a", seed_prefill_tps=2000, seed_decode_tps=100))
    r = mk_router({"a": st}, tmp_path)
    for _ in range(LEN_WINDOW_N):
        r.learner.record_request("a", prompt_tokens=400, output_tokens=2000,
                                 prefill_s=0.2, decode_s=20.0)
    est = r.learner.gen_len_estimate("a", fallback=400)
    assert est == pytest.approx(2000.0)               # full ring: pure median
    j = mk_job("j", out=est)
    j.input_tokens = 400
    br = r._backend_eta(st, j)
    assert br.decode == pytest.approx(20.0)           # 2000/100, not 400/100
    assert br.total > 15.0


def test_safety_slow_backend_stays_eligible(tmp_path):
    """Slow must never mean dead. A warm slow box stays a finite, honestly
    priced candidate - and for a short job it still beats a cold fast box,
    exactly as before the re-pricing."""
    slow = _loaded(mk_state("slow", seed_decode_tps=35))
    fast = mk_state("fast", seed_decode_tps=270, seed_cold_load_s=75)
    fast.state = State.ONLINE_IDLE
    r = mk_router({"slow": slow, "fast": fast}, tmp_path)
    job = mk_job("j", out=200)
    job.input_tokens = 100
    br_slow = r._backend_eta(slow, job)
    assert br_slow.total < INF                        # eligible, not excluded
    assert br_slow.decode == pytest.approx(200 / 35)  # priced at its own rate
    assert r.best_backend(job).backend_id == "slow"   # short job: warm wins


def test_safety_selection_does_not_regress_under_load(tmp_path):
    """Load-aware selection is untouched: a saturated fast box still prices
    its queue residue and still loses to the free slower box - the new
    length estimate does not paper over a busy machine."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))   # fast, busy
    a.active.append(InFlightHandle(rid="busy", dispatched_at=time.time() - 10,
                                   eta_total_s=20.0))           # ~10 s left
    b = _loaded(mk_state("b", slots=1, seed_decode_tps=100))    # free, slower
    r = mk_router({"a": a, "b": b}, tmp_path)
    job = mk_job("j", out=100)
    job.input_tokens = 100
    br_a = r._backend_eta(a, job)
    assert br_a.queue_wait == pytest.approx(10.0, abs=0.5)      # load priced
    assert r.best_backend(job).backend_id == "b"                # free box wins


def test_safety_sticky_window_correct(tmp_path):
    """Stickiness semantics survive the re-pricing: the credit belongs to
    the session's sticky box, is subtracted exactly once (0.3.4), the total
    stays positive, and the TTFT watchdog still faces the FULL prefill
    (0.4.3 invariant - br.prefill is never discounted)."""
    a = _loaded(mk_state("a", seed_prefill_tps=1000, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    _feed_cache_evidence(r, "a", 20, cached=4000)

    def job(sticky):
        j = mk_job("j", out=10)
        j.input_tokens = 4000                          # 4 s of prefill
        j.session_key = "s1"
        if sticky:
            j.sticky_preferred = "a"
        return j

    br_plain = r._backend_eta(a, job(False))
    br_sticky = r._backend_eta(a, job(True))
    assert br_plain.prefill == pytest.approx(4.0)     # watchdog faces full
    assert br_sticky.prefill == pytest.approx(4.0)
    assert br_plain.total - br_sticky.total == pytest.approx(br_sticky.cache_discount)
    assert br_sticky.total > 0
    assert br_sticky.cache_discount == pytest.approx(4.0 * 0.95)


def test_safety_cold_load_and_queue_costs_intact(tmp_path):
    """The cold-load prior and the queue-residue price are untouched by the
    re-pricing: an idle box is still charged its cold load, a saturated box
    still carries its residue, and both fold into the total."""
    cold = mk_state("cold", seed_decode_tps=100, seed_cold_load_s=75)
    cold.state = State.ONLINE_IDLE
    busy = _loaded(mk_state("busy", slots=1, seed_decode_tps=300))
    busy.active.append(InFlightHandle(rid="b", dispatched_at=time.time() - 10,
                                      eta_total_s=20.0))         # ~10 s left
    r = mk_router({"cold": cold, "busy": busy}, tmp_path)
    job = mk_job("j", out=200)
    job.input_tokens = 100
    br_cold = r._backend_eta(cold, job)
    br_busy = r._backend_eta(busy, job)
    assert br_cold.load_wait == pytest.approx(75)               # cold prior
    assert br_busy.queue_wait == pytest.approx(10.0, abs=0.5)   # residue
    assert br_cold.total >= br_cold.load_wait
    assert br_busy.total >= br_busy.queue_wait


def test_learned_speeds_override_seeds(tmp_path):
    st = _loaded(mk_state("a", seed_decode_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    # 20 tokens: above MIN_DECODE_SAMPLE_TOKENS, the size at which a sample
    # may teach the decode rate at all (tiny replies land inside the timing
    # floor and are pure noise)
    r.learner.record_request("a", prompt_tokens=100, output_tokens=20,
                             prefill_s=0.1, decode_s=20.0)   # 1 tok/s reality
    br = r._backend_eta(st, mk_job("j", out=20))
    assert br.decode == pytest.approx(20.0)        # 20 tok at 1 tok/s
    # without learning the seed would have said 20/1000 = 0.02 s
    assert br.decode > 0.02 * 100


def test_learned_token_ratio_scales_prefill_window(tmp_path):
    """Storm fix 3: prefill_tps is learned in ENGINE tokens (usage.
    prompt_tokens) while job.input_tokens is the chars/4 estimate - on
    structured prompts (JSON tools/args) the estimate undercounts and the
    TTFT window would be priced on work the engine never sees. The router
    scales the prefill by the learned ratio."""
    st = _loaded(mk_state("a", seed_prefill_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    job = mk_job("j", out=10)
    job.input_tokens = 4000
    # neutral ratio: the old pricing exactly
    assert r._backend_eta(st, job).prefill == pytest.approx(4.0)
    # the engine's tokenizer counts 1.5x the estimate: the same 4000
    # estimated tokens are 6000 real tokens of work
    r.learner.get("a").token_ratio = 1.5
    assert r._backend_eta(st, job).prefill == pytest.approx(6.0)
    # a zero ratio (NULL column via the defensive loader) must fall back
    # to neutral: 0 would zero the window and make every box look instant
    r.learner.get("a").token_ratio = 0.0
    assert r._backend_eta(st, job).prefill == pytest.approx(4.0)


def test_consecutive_kills_reprice_the_window_no_reset_needed(tmp_path):
    """Storm hardening, priced end-to-end: a cold box (nothing learned) is
    priced off its optimistic config seed - and the seed is exactly what
    the kills contradict. The 0.4.1 gate blocked every correction at
    prefill_tps == 0, so retries reused the same too-short window and the
    fleet only recovered via a manual stats reset. Now the escalation
    point (2nd consecutive kill) seeds the censored bound into the
    learner and the very next dispatch prices a realistic window: the
    router self-corrects from traffic alone."""
    st = _loaded(mk_state("a", seed_prefill_tps=1500))
    r = mk_router({"a": st}, tmp_path)
    job = mk_job("j", out=10)
    job.input_tokens = 3400
    # optimistic seed pricing: 3400 / 1500 ~= 2.3 s - the window shape
    # that killed healthy engines in the live storm
    assert r._backend_eta(st, job).prefill == pytest.approx(3400 / 1500)
    # kill 1 (streak 1): weak evidence, the seed stays in charge
    r.learner.record_overrun("a", prompt_tokens=3400, window_s=30.0)
    assert r._backend_eta(st, job).prefill == pytest.approx(3400 / 1500)
    # kill 2 (escalation): 3400 tokens unprocessed in a 30 s window bound
    # the true rate at ~113 tok/s - the window is now priced on the
    # measurement, ~13x longer, without any human touching the stats
    r.learner.record_overrun("a", prompt_tokens=3400, window_s=30.0)
    assert r.learner.get("a").prefill_tps == pytest.approx(3400 / 30.0)
    assert r._backend_eta(st, job).prefill == pytest.approx(30.0)


# ---------- dispatch queue ----------

async def test_dispatch_waits_for_free_slot(tmp_path):
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    j1 = mk_job("j1", out=10)
    bid1, _, h1, _ = await r.submit(j1)
    assert bid1 == "a" and len(a.active) == 1

    t2 = asyncio.create_task(r.submit(mk_job("j2", out=10)))
    await asyncio.sleep(0.05)                      # j2 must still be waiting
    assert len(r.waiting) == 1
    await r.finish(j1)
    bid2, _, h2, bd2 = await asyncio.wait_for(t2, timeout=2)
    assert bid2 == "a" and h2 is not h1
    assert bd2["scores"]["a"] < INF


async def test_queue_timeout(tmp_path):
    """Wait past the deadline is a RETRYABLE shed (0.5.1), not the old
    terminal timeout: the job leaves the queue and QueueShed carries a
    drain-based Retry-After hint. Cold start (no lifetime observations) =>
    the deadline is the floor, so max_queue_wait_s still bounds the wait."""
    a = _loaded(mk_state("a", slots=1))
    a.active.append(InFlightHandle("busy", time.time(), 999.0))
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=0.2)
    with pytest.raises(QueueShed) as ei:
        await r.submit(mk_job("j"))
    assert ei.value.retry_after_s > 0
    assert r.waiting == []


async def test_queued_decision_reason_says_so(tmp_path):
    """A job dispatched after waiting must say so in its reason: scoring
    happens when the slot frees, so without the note it would report
    'ready now' beside a non-zero waited column."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    j1 = mk_job("j1", out=10)
    await r.submit(j1)
    t2 = asyncio.create_task(r.submit(mk_job("j2", out=10)))
    await asyncio.sleep(0.15)                       # j2 queues behind j1
    assert "queued" not in r.decisions[-1]["reason"]  # j1: dispatched instantly
    await r.finish(j1)
    await asyncio.wait_for(t2, timeout=2)
    d = r.decisions[-1]
    assert d["waited_s"] >= 0.1
    assert "queued" in d["reason"]


async def test_dispatch_reason_leads_with_wait_and_carries_parts(tmp_path):
    """Regression: 'ready now (queued 20.0s for a slot)' read as a
    contradiction. A dispatched-after-wait reason must LEAD with the wait,
    and the decision must carry the numeric breakdown + alternatives."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    j1 = mk_job("j1", out=10)
    await r.submit(j1)
    t2 = asyncio.create_task(r.submit(mk_job("j2", out=10)))
    await asyncio.sleep(0.15)                       # j2 queues behind j1
    assert r.decisions[-1]["reason"] == "ready now"  # j1: dispatched at once
    await r.finish(j1)
    await asyncio.wait_for(t2, timeout=2)
    d = r.decisions[-1]
    assert d["waited_s"] >= 0.1
    assert d["reason"].startswith("queued") and "starts now" in d["reason"]
    assert "ready now" not in d["reason"]
    assert d["parts"]["decode_s"] > 0               # numeric breakdown present
    assert d["parts"]["out_pred"] == 10             # 0.5.0: priced length visible
    assert d["parts"]["cache_remainder"] is None    # no sticky session -> no credit
    assert d["alternatives"]["a"] < INF


def test_decision_parts_expose_cache_credit_and_priced_length(tmp_path):
    """0.5.0 observability: a sticky decision must record WHAT it paid for -
    the robust length prediction (out_pred) and the cache remainder the
    credit shrinks from - so a decision can be read back against its
    actual. Learned full-hit evidence drives the remainder to the floor."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    _feed_cache_evidence(r, "a", 20, cached=4000)   # full-hit evidence
    br = r._backend_eta(a, mk_job("j1", out=30, input_tokens=4000,
                                  session_key="k", sticky_preferred="a"))
    parts = r._parts(br)
    assert parts["out_pred"] == 30                  # priced generation length
    assert parts["cache_remainder"] == 0.05         # learned floor, not static
    assert parts["cache_saves_s"] > 0
    # non-sticky job on the same backend: no credit claimed at all
    br2 = r._backend_eta(a, mk_job("j2", out=30, input_tokens=4000))
    parts2 = r._parts(br2)
    assert parts2["cache_remainder"] is None
    assert parts2["cache_saves_s"] == 0


def test_cache_saving_claimed_only_when_visible(tmp_path):
    """'cached prompt saves 0.0s' must never reach the UI: below ~0.05 s the
    discount rounds to nothing and the claim only confused readers."""
    a = _loaded(mk_state("a", seed_prefill_tps=2000))
    r = mk_router({"a": a}, tmp_path)
    small = r._backend_eta(a, mk_job("j1", input_tokens=100, session_key="k",
                                     sticky_preferred="a"))
    assert "saves" not in small.reason               # 0.04 s discount: hidden
    big = r._backend_eta(a, mk_job("j2", input_tokens=20000, session_key="k",
                                   sticky_preferred="a"))
    assert "cached prompt saves" in big.reason       # 8.5 s discount: shown


async def test_cancelled_waiter_removed_from_queue(tmp_path):
    """Client disconnect while queued must not leave the job in the router."""
    a = _loaded(mk_state("a", slots=1))
    a.active.append(InFlightHandle("busy", time.time(), 999.0))
    r = mk_router({"a": a}, tmp_path)
    t = asyncio.create_task(r.submit(mk_job("j")))
    while not r.waiting:
        await asyncio.sleep(0.01)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    await asyncio.sleep(0.05)                      # let any cleanup task run
    assert r.waiting == [], "cancelled job leaked into the waiting queue"


async def test_cancel_after_dispatch_repumps_queue(tmp_path):
    """Regression (final review B/F4): a task cancelled AFTER its job was
    dispatched - i.e. inside the window between the pump setting the job's
    event and the waiter resuming - released the slot but never re-pumped
    (finish() is not cancellation-safe: its awaits would be cancelled too),
    so the next waiter sat behind a FREE slot until its own divert timer.
    A detached pump nudge must dispatch it immediately.

    The window is one event-loop iteration wide, so it is pinned with a
    gated event: dispatch proceeds normally, but the dispatch target's
    resume from wait() is held until the test cancels it."""
    a = _loaded(mk_state("a", slots=1))
    r = mk_router({"a": a}, tmp_path, divert_wait_s=5.0, max_queue_wait_s=5.0)

    class _HeldEvent(asyncio.Event):
        def __init__(self):
            super().__init__()
            self.gate = asyncio.Event()

        async def wait(self):
            await super().wait()          # dispatch happened
            await self.gate.wait()        # ...but hold the resume here

    j1 = mk_job("j1")
    j1._event = _HeldEvent()
    t1 = asyncio.create_task(r.submit(j1))
    while not j1._event.is_set():
        await asyncio.sleep(0.01)                      # j1 dispatched
    j2 = mk_job("j2")
    t2 = asyncio.create_task(r.submit(j2))
    while not r.waiting:
        await asyncio.sleep(0.01)                      # j2 queued: slot full
    t1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t1
    # the freed slot must wake j2 without any external event
    await asyncio.wait_for(j2._event.wait(), timeout=2)
    bid, _st, h, _bd = await asyncio.wait_for(t2, timeout=2)
    assert bid == "a" and h is not None and not h.done
    assert r.waiting == []


async def test_two_slots_dispatch_in_parallel(tmp_path):
    a = _loaded(mk_state("a", slots=2, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    j1 = mk_job("j1"); j2 = mk_job("j2")
    await asyncio.gather(r.submit(j1), r.submit(j2))
    assert len(a.active) == 2


def test_stale_inflight_eta_priced_not_zero(tmp_path):
    """A handle whose predicted finish has PASSED but whose job still runs
    is stale (contention episodes do exactly this). It must not read as
    'ready now' - price the overrun so far instead."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=300))
    a.active.append(InFlightHandle(rid="stuck", dispatched_at=time.time() - 30,
                                   eta_total_s=20.0))     # 10 s past its ETA
    r = mk_router({"a": a}, tmp_path)
    br = r._backend_eta(a, mk_job("j", out=100))
    assert br.queue_wait == pytest.approx(10.0, abs=0.5)


async def test_queue_diverts_to_free_machine_after_wait(tmp_path):
    """An aged job behind a stuck best machine escapes to a free machine
    instead of piling up to the queue cap (benchmark queue-storm fix)."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))   # best, stuck
    # stuck just past its (tiny) ETA: stale residue ~0.1 s keeps "a" the
    # nominal best, but its slot is full
    a.active.append(InFlightHandle("stuck", time.time() - 1.0, 0.9))
    b = _loaded(mk_state("b", slots=1, seed_decode_tps=10))     # free, slower
    r = mk_router({"a": a, "b": b}, tmp_path,
                  divert_wait_s=0.05, max_queue_wait_s=5.0)
    bid, _st, h, _bd = await asyncio.wait_for(r.submit(mk_job("j", out=10)),
                                              timeout=2)
    assert bid == "b", "aged job must escape to the free machine"
    assert h is not None and r.waiting == []


async def test_young_job_keeps_waiting_for_best_machine(tmp_path):
    """The slop bound keeps the early escape honest: a young job only
    leaves its best machine for a free one whose projected wait is within
    divert_slop of the full machine's. Here the free machine is ~100x
    slower on decode - far outside the slop - so the job holds its place
    until the deadline sheds it (retryable QueueShed, 0.5.1), not onto the
    slower free machine."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    a.active.append(InFlightHandle("stuck", time.time() - 1.0, 0.9))
    b = _loaded(mk_state("b", slots=1, seed_decode_tps=10))
    r = mk_router({"a": a, "b": b}, tmp_path,
                  divert_wait_s=5.0, max_queue_wait_s=0.2)
    with pytest.raises(QueueShed):
        await r.submit(mk_job("j", out=10))
    assert r.waiting == []


async def test_burst_spreads_to_idle_machines_without_waiting(tmp_path):
    """Regression (concurrent-agent collapse): N concurrent requests all
    price the same fast box lowest. While that box is saturated - its
    running job priced near its predicted finish, so the box still wins
    the sort - the waiters used to sit the full divert_wait_s before
    anything looked around, while slower machines idled. A free machine
    within divert_slop of the full machine's projected wait must take the
    job on the first pump pass instead."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    # stuck just past its (tiny) ETA: stale residue ~0.1 s keeps "a" the
    # nominal best, but its slot is full - the pile-up shape of the live
    # incident (one fast box saturated, everyone else idle)
    a.active.append(InFlightHandle("stuck", time.time() - 1.0, 0.9))
    b = _loaded(mk_state("b", slots=1, seed_decode_tps=500))    # free, slower
    c = _loaded(mk_state("c", slots=1, seed_decode_tps=480))    # free, slower
    r = mk_router({"a": a, "b": b, "c": c}, tmp_path,
                  divert_wait_s=5.0, max_queue_wait_s=30.0)
    # both waiters must be placed by the 2 s deadline - the 5 s divert
    # backstop would time the wait_for out if the early escape regressed
    t1 = asyncio.create_task(r.submit(mk_job("j1", out=150)))
    t2 = asyncio.create_task(r.submit(mk_job("j2", out=150)))
    bid1, _st, _h1, _bd = await asyncio.wait_for(t1, timeout=2)
    bid2, _st, _h2, _bd = await asyncio.wait_for(t2, timeout=2)
    assert {bid1, bid2} == {"b", "c"}, \
        "waiters must spread to the idle machines, not pile onto the fast one"
    # the next waiter has nowhere free to go: it holds its place (aging
    # into the backstop is correct) and is removed cleanly on cancel
    j3 = mk_job("j3", out=150)
    t3 = asyncio.create_task(r.submit(j3))
    await asyncio.sleep(0.2)
    assert r.waiting == [j3]
    t3.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t3


async def test_reaper_detaches_zombie_handles(tmp_path):
    """Handles older than request_timeout_s + margin cannot belong to a live
    request: every pump pass must detach them, or one leaked handle
    deadlocks the whole queue behind a phantom slot (the live 0.3.0
    incident)."""
    states = {"a": _loaded(mk_state("a", seed_decode_tps=100))}
    r = mk_router(states, tmp_path)
    zombie = InFlightHandle("zombie", time.time() - 99_999, 5.0)
    fresh = InFlightHandle("fresh", time.time(), 5.0)
    states["a"].active.extend([zombie, fresh])
    await r.on_event("state_change")        # any pump pass sweeps
    assert zombie.done and zombie not in states["a"].active
    assert not fresh.done and fresh in states["a"].active


async def test_reaper_spares_a_stream_that_is_still_ticking(tmp_path):
    """Regression (final review N5): the reaper aged handles from dispatch
    time, so a healthy stream running longer than request_timeout_s +
    margin (httpx bounds idle gaps, not total stream time) had its slot
    freed mid-flight -> phantom slot -> oversubscription. Age from the
    last tick instead: a ticking handle survives, a silent one is reaped."""
    states = {"a": _loaded(mk_state("a", seed_decode_tps=100))}
    r = mk_router(states, tmp_path)
    live = InFlightHandle("live", time.time() - 99_999, 5.0)
    live.last_tick = time.time() - 1.0            # still producing chunks
    silent = InFlightHandle("silent", time.time() - 99_999, 5.0)
    states["a"].active.extend([live, silent])
    await r.on_event("state_change")
    assert not live.done and live in states["a"].active, \
        "a ticking stream was reaped mid-flight"
    assert silent.done and silent not in states["a"].active


async def test_submit_after_backend_removed_raises_runtime_error(tmp_path):
    """Regression (final review N3): an admin DELETE landing between
    dispatch and the waiter's resume made submit() index states directly -
    KeyError escaped past chat()'s (TimeoutError, RuntimeError) guard as a
    bare 500. A vanished backend must surface as RuntimeError (clean 502),
    mirroring the cancelled-dispatch verdict."""
    states = {"a": _loaded(mk_state("a"))}
    r = mk_router(states, tmp_path)
    job = mk_job("j")
    job.backend_id = "a"
    job.handle = InFlightHandle("j", time.time(), 5.0)
    job._event.set()                    # dispatched; resume window open
    states.clear()                      # admin DELETE /admin/api/backends/a
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(r.submit(job), timeout=2.0)


# ---------- anti-starvation aging ----------

def test_aging_shrinks_priority_of_waiters(tmp_path):
    states = {"a": _loaded(mk_state("a", seed_decode_tps=100))}
    r = mk_router(states, tmp_path, aging_tau_s=30.0)
    fresh = mk_job("fresh", out=6000)              # eta ~60 s
    aged = mk_job("aged", out=10000)               # eta ~100 s
    aged.created_at = time.time() - 120            # waited 4 tau
    assert r._priority(aged) < r._priority(fresh), \
        "a 4-tau-old long job must outrank a fresh shorter one"


async def test_starvation_guarantee_dispatch_order(tmp_path):
    """A long job that has waited long enough must be dispatched before a
    fresh short job with a better raw ETA."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path, aging_tau_s=30.0)
    a.active.append(InFlightHandle("busy", time.time(), 5.0))

    long_job = mk_job("long", out=2000)            # eta 2 s
    await asyncio.sleep(0)
    long_job.created_at = time.time() - 600        # waited 20 tau
    tl = asyncio.create_task(r.submit(long_job))
    while not r.waiting:
        await asyncio.sleep(0.01)
    ts = asyncio.create_task(r.submit(mk_job("short", out=100)))   # eta 0.1 s, fresh
    while len(r.waiting) < 2:
        await asyncio.sleep(0.01)
    assert r.waiting[0].rid == "long", "aged long job must jump the queue"

    a.active.clear()
    await r.on_event("slot_freed")
    bj, _, _, _ = await asyncio.wait_for(tl, timeout=2)
    assert long_job.backend_id == "a"
    # short job is still queued behind the just-dispatched long one
    assert [j.rid for j in r.waiting] == ["short"]
    ts.cancel()
    try:
        await ts
    except (asyncio.CancelledError, TimeoutError, RuntimeError):
        pass


# ---------- bookkeeping ----------

async def test_decisions_recorded(tmp_path):
    a = _loaded(mk_state("a"))
    r = mk_router({"a": a}, tmp_path)
    await r.submit(mk_job("j"))
    assert r.decisions and r.decisions[-1]["backend"] == "a"
    assert "eta_s" in r.decisions[-1]


# ---------- hot-remove resilience (admin DELETE mid-flight) ----------

async def test_finish_tolerates_removed_backend(tmp_path):
    """Admin hot-remove pops the backend from states while a job is in
    flight. finish() must not KeyError - a dead bookkeeping reference must
    never stall the dispatch queue."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    b = _loaded(mk_state("b", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a, "b": b}, tmp_path)
    job = mk_job("j1")
    bid, _st, _h, _bd = await r.submit(job)
    assert bid == "a"
    r.states.pop("a")                      # simulate admin DELETE mid-flight
    await r.finish(job)                    # must not raise
    j2 = mk_job("j2")
    bid2, _s2, _h2, _b2 = await asyncio.wait_for(r.submit(j2), timeout=2)
    assert bid2 == "b", "queue must keep flowing after a hot-remove"


def test_release_slot_tolerates_removed_backend(tmp_path):
    """The cancel/timeout cleanup path shares finish()'s bookkeeping; it too
    must survive the backend disappearing."""
    a = _loaded(mk_state("a", slots=1))
    r = mk_router({"a": a}, tmp_path)
    handle = InFlightHandle("j1", time.time(), 5.0)
    a.active.append(handle)
    job = mk_job("j1")
    job.backend_id = "a"
    job.handle = handle
    r.states.pop("a")                      # hot-removed mid-flight
    r.release_slot(job)                    # must not raise
    assert handle.done


def test_unknown_state_charges_cold_load(tmp_path):
    """A freshly added (never-probed) backend must not look instantly-ready:
    charge the cold-load prior like an idle machine, so early jobs are not
    dumped onto an unverified box before the first probe lands."""
    st = mk_state("a", seed_cold_load_s=30.0)   # state starts UNKNOWN
    assert st.state == State.UNKNOWN
    r = mk_router({"a": st}, tmp_path)
    br = r._backend_eta(st, mk_job("j"))
    assert br.load_wait == 30.0


# ---------- stress: cancel storms, total outage, flapping ----------

async def test_cancel_storm_keeps_queue_consistent(tmp_path):
    """Many clients disconnect at once while queued: the queue must drain
    cleanly and keep serving afterwards (no leaked waiters, no stalled pump)."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    j0 = mk_job("j0")
    bid0, _s0, _h0, _bd0 = await r.submit(j0)      # occupies the only slot
    assert bid0 == "a"
    tasks = [asyncio.create_task(r.submit(mk_job(f"c{i}"))) for i in range(20)]
    await asyncio.sleep(0.1)                       # let them all queue up
    assert len(r.waiting) == 20
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert r.waiting == [], "cancelled waiters must not leak"
    await r.finish(j0)                             # slot frees
    bid, _s1, _h1, _bd1 = await asyncio.wait_for(r.submit(mk_job("next")), timeout=2)
    assert bid == "a", "queue must keep flowing after a cancel storm"


async def test_all_offline_waits_then_recovers(tmp_path):
    """With every backend offline, submit waits (a machine may come back)
    and sheds cleanly at the deadline (retryable QueueShed, 0.5.1); if one
    recovers while a job waits, it dispatches."""
    a = mk_state("a", slots=1)
    a.state = State.OFFLINE
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=0.3)
    with pytest.raises(QueueShed):
        await r.submit(mk_job("j"))
    assert r.waiting == []

    jf = mk_job("j2")                              # recovery while waiting
    t = asyncio.create_task(r.submit(jf))
    await asyncio.sleep(0.05)
    assert len(r.waiting) == 1
    a.state = State.ONLINE_LOADED
    await r.on_event("state_change")
    bid, _s, _h, _bd = await asyncio.wait_for(t, timeout=2)
    assert bid == "a"


async def test_flapping_backend_no_leak_no_stall(tmp_path):
    """A machine that dies and returns while jobs wait must park them (not
    drop or duplicate) and dispatch them the moment it is back."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path)
    for i in range(3):
        busy = InFlightHandle(f"busy{i}", time.time(), 999.0)
        a.active.append(busy)                     # slot occupied -> job waits
        jf = mk_job(f"f{i}")
        t = asyncio.create_task(r.submit(jf))
        await asyncio.sleep(0.05)
        assert len(r.waiting) == 1
        a.state = State.OFFLINE                   # dies mid-wait
        await r.on_event("state_change")
        assert len(r.waiting) == 1, "waiter must park, not vanish"
        a.state = State.ONLINE_LOADED             # returns...
        a.active.remove(busy)                     # ...and its slot frees
        await r.on_event("state_change")
        bid, _s, _h, _bd = await asyncio.wait_for(t, timeout=2)
        assert bid == "a"
        await r.finish(jf)
    assert r.waiting == []


# ---------- 0.4.1 fix 5: phantom-cold hedge ----------

def test_phantom_cold_priced_when_unload_timer_should_have_fired(tmp_path):
    """The engine unloads its model after idle_unload_s without traffic, but
    Waypoint's state machine only learns that at the next probe. A dispatch
    into the gap must be priced as cold: the warm-TTFT promise it would get
    otherwise folds the load into the prefill window and the watchdog kills
    every request (the live 0.4.0 pattern behind the s2 cancel storm)."""
    st = _loaded(mk_state("a", idle_unload_s=120.0, seed_cold_load_s=8.0))
    st.last_busy = time.time() - 300        # idle 5 min > the 120 s timer
    r = mk_router({"a": st}, tmp_path)
    br = r._backend_eta(st, mk_job("j"))
    assert br.load_wait == 8.0
    assert "cold load" in br.reason
    # traffic through Waypoint restarts the engine's timer: warm again
    st.last_busy = time.time()
    br = r._backend_eta(st, mk_job("j"))
    assert br.load_wait == 0.0


def test_phantom_cold_guards(tmp_path):
    """Guards on the hedge: idle_unload_s=0 (never unload) keeps a loaded
    box warm regardless of age; a box never dispatched through Waypoint
    falls back to last_change (state transitions) as the idle clock."""
    st_a = _loaded(mk_state("a", idle_unload_s=0.0, seed_cold_load_s=8.0))
    st_a.last_busy = time.time() - 100000      # age irrelevant: never unloads
    st_b = _loaded(mk_state("b", idle_unload_s=120.0, seed_cold_load_s=8.0))
    assert st_b.last_busy is None              # never dispatched via Waypoint
    st_b.last_change = time.time() - 300
    r = mk_router({"a": st_a, "b": st_b}, tmp_path)
    assert r._backend_eta(st_a, mk_job("j")).load_wait == 0.0
    assert r._backend_eta(st_b, mk_job("j")).load_wait == 8.0
    # recently transitioned: warm
    st_b.last_change = time.time()
    assert r._backend_eta(st_b, mk_job("j")).load_wait == 0.0


# ---------- 0.4.5: thermal hold gate ----------

def test_thermal_hold_excludes_from_routing(tmp_path):
    """A held backend prices as INF even when it is the fastest box: the
    guard's latch is a machine-level gate like `enabled`, checked before
    everything else except the user's own disable."""
    hot = _loaded(mk_state("hot", seed_decode_tps=1000))     # fastest box
    hot.thermal_hold = True
    hot.temp_c = 93.5
    cool = _loaded(mk_state("cool", seed_decode_tps=10))
    r = mk_router({"hot": hot, "cool": cool}, tmp_path)
    br = r._backend_eta(hot, mk_job("j"))
    assert br.total == INF and "thermal hold" in br.reason
    assert "93.5 C" in br.reason
    assert r.best_backend(mk_job("j")).backend_id == "cool"
    # release: the latch drops, routing resumes on the next scoring pass
    hot.thermal_hold = False
    assert r.best_backend(mk_job("j")).backend_id == "hot"


def test_thermal_hold_reason_without_reading(tmp_path):
    """Held with the last reading lost (restart, cleared state): the reason
    still excludes, it just cannot quote a temperature."""
    st = _loaded(mk_state("a"))
    st.thermal_hold = True
    r = mk_router({"a": st}, tmp_path)
    br = r._backend_eta(st, mk_job("j"))
    assert br.total == INF and "thermal hold" in br.reason


def test_thermal_hold_beats_stickiness_and_diversion(tmp_path):
    """The hold is checked in the ETA gate every scoring pass uses, so no
    scheduling path (stickiness preference, free-slot diversion escape)
    can route into a hot box."""
    hot = _loaded(mk_state("hot", seed_decode_tps=1000))
    hot.thermal_hold = True
    hot.temp_c = 91.0
    cool = _loaded(mk_state("cool", seed_decode_tps=10))
    r = mk_router({"hot": hot, "cool": cool}, tmp_path)
    job = mk_job("j")
    job.sticky_preferred = "hot"
    assert r.best_backend(job).backend_id == "cool"
    assert r._best_free_slot(job).backend_id == "cool"


# ---------- 0.5.1: adaptive queue admission ----------

def test_deadline_is_floor_on_cold_start(tmp_path):
    """Cold start (nothing observed yet) => the deadline is EXACTLY the
    floor, so a fleet with no history keeps the 0.5.0 behaviour to the
    second - no shedding regression before anything is known."""
    a = _loaded(mk_state("a"))
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=120.0)
    assert r._queue_deadline_s() == 120.0


def test_deadline_tracks_observed_lifetimes(tmp_path):
    """The deadline is DERIVED from the fleet (product rule: no fleet
    constants): fast observed in-system times keep it at the floor; slow
    ones grow it to p90 x margin; the ceiling caps it; it never drops
    below the floor."""
    a = _loaded(mk_state("a"))
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=120.0)

    r._lifetimes.extend([10.0] * 5)                    # fast regime
    assert r._queue_deadline_s() == 120.0              # p90*1.4=14 < floor

    r._lifetimes.clear()
    r._lifetimes.extend([100.0] * 5)                   # slow regime
    assert r._queue_deadline_s() == pytest.approx(140.0)   # 100*1.4 > floor

    r.queue_ceiling_s = 130.0                          # operator hard bound
    r._lifetimes.clear()
    r._lifetimes.extend([200.0] * 5)                  # 200*1.4=280, capped
    assert r._queue_deadline_s() == pytest.approx(130.0)


async def test_slow_regime_waiter_outlives_the_floor(tmp_path):
    """A waiter is judged against the ROLLING deadline, not an
    admission-time snapshot: with a slow regime observed (p90 lifetime x
    margin > floor), a job that the old fixed cap would have killed at the
    floor keeps waiting for its slot."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=0.3,
                  queue_poll_tick_s=0.05)
    a.active.append(InFlightHandle("busy", time.time(), 999.0))  # full -> waits
    r._lifetimes.extend([1.0] * 5)          # observed slow regime -> deadline 1.4

    t = asyncio.create_task(r.submit(mk_job("j")))
    await asyncio.sleep(0.6)                # past the 0.3 floor, under 1.4
    assert not t.done(), "waiter shed at the floor despite the slow regime"
    a.active.clear()
    await r.on_event("slot_freed")
    bid, _s, _h, _bd = await asyncio.wait_for(t, timeout=2)
    assert bid == "a"


async def test_stalled_fleet_sheds_waiters_early(tmp_path):
    """A fleet with a wedged handle and NO sign of life sheds its waiters
    after the stall limit - they are not made to queue behind a corpse up
    to the full deadline."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=100.0,   # deadline far
                  queue_stall_limit_s=0.3, queue_poll_tick_s=0.05)
    # wedged handle: dispatched long ago, nothing since (no tick, no token)
    a.active.append(InFlightHandle("wedged", time.time() - 5.0, 999.0))

    t0 = time.time()
    with pytest.raises(QueueShed) as ei:
        await r.submit(mk_job("j"))
    elapsed = time.time() - t0
    assert "no progress" in ei.value.reason
    assert elapsed < 2.0, f"stall shed took {elapsed:.1f}s (should be ~limit)"


async def test_dispatch_in_shed_gap_wins(tmp_path):
    """A dispatch landing while a shed verdict is pending must WIN: the job
    runs, it is not shed. The shed branch re-checks queue membership under
    the lock; a job pump already dispatched is not there, so the verdict
    yields and the loop resolves the dispatch."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=0.15,
                  queue_poll_tick_s=0.05)
    a.active.append(InFlightHandle("busy", time.time(), 999.0))  # full -> waits

    job = mk_job("j")
    real = r._shed_reason
    raced = {"done": False}

    def shed_reason(j):
        reason = real(j)
        if reason is not None and not raced["done"]:
            raced["done"] = True
            # simulate pump dispatching j in the gap: popped from waiting,
            # event set, backend + handle attached
            if j in r.waiting:
                r.waiting.remove(j)
            h = InFlightHandle(rid=j.rid, dispatched_at=time.time(),
                               eta_total_s=5.0)
            a.active.append(h)
            j.handle = h
            j.backend_id = "a"
            j.breakdown = {"eta_s": 1.0, "reason": "test-dispatch"}
            j._event.set()
        return reason

    r._shed_reason = shed_reason
    bid, st, h, bd = await asyncio.wait_for(r.submit(job), timeout=2)
    assert bid == "a", "a dispatched job must not be shed by a pending verdict"
    assert raced["done"]


async def test_resubmit_measures_wait_since_queue_entry(tmp_path):
    """Failover re-queues the SAME Job object (the proxy clears the
    dispatch and re-submits). The deadline must measure the wait since
    (re-)entry (queued_at), NOT the request's total age (created_at) - a
    re-queued job gets a fresh deadline, not an instant shed for its whole
    life."""
    a = _loaded(mk_state("a", slots=1, seed_decode_tps=1000))
    r = mk_router({"a": a}, tmp_path, max_queue_wait_s=0.5,
                  queue_poll_tick_s=0.05)
    a.active.append(InFlightHandle("busy", time.time(), 999.0))  # full -> waits

    job = mk_job("j")
    job.created_at = time.time() - 30        # request is 30s old (past attempts)
    t = asyncio.create_task(r.submit(job))
    await asyncio.sleep(0.25)                # under the 0.5 deadline
    assert not t.done(), \
        "re-queued job shed instantly on its total age instead of its wait"
    a.active.clear()
    await r.on_event("slot_freed")
    bid, _s, _h, _bd = await asyncio.wait_for(t, timeout=2)
    assert bid == "a"


def test_lifetime_observation_gates_on_completed_jobs(tmp_path):
    """The adaptive deadline learns only from jobs that ran to completion.
    A censored sample - cancelled, upstream error, pre-output failover -
    never ran to completion and must not teach the deadline from a
    truncated distribution. A stream that spoke its first token and closed
    with the verdict open DOES count (it ran)."""
    a = _loaded(mk_state("a"))
    r = mk_router({"a": a}, tmp_path)
    h = InFlightHandle("j", time.time() - 10.0, 5.0)   # dispatched 10s ago

    def observe(outcome, first_token=None):
        r._lifetimes.clear()
        job = mk_job("j")
        job.queued_at = time.time() - 10.0
        job.handle = h
        h.first_token_at = first_token
        r._observe_completion(job, outcome)
        return list(r._lifetimes)

    assert observe("cancelled") == []                  # censored: excluded
    assert observe("upstream_error") == []             # censored: excluded
    assert observe(None) == []                         # no token, no verdict: out
    assert observe(None, first_token=time.time()) != []  # spoke, ran: counted
    assert observe("done") != []                       # completed: counted


# ---------- fleet audit 2027-01-01: depth-aware prefill pricing ----------

def test_learned_depth_rates_price_per_bucket(tmp_path):
    """The router prices each prompt at the learned rate for ITS depth
    (shrunk toward the global rate while bucket evidence is thin), not at
    the blended global rate alone - a box that is fast at shallow prompts
    and slow at deep ones (the fleet-audit signature: ~11.8K tok/s
    shallow vs ~419-1691 deep) gets priced honestly at both.

    Feed (deep evidence FIRST - see the note below): two deep samples
    @1000 tok/s (20000 tok / 20.0s), then two shallow @10000 tok/s
    (2000 tok / 0.2s) - the audit's signature direction: ~10x slower deep.
    Trace: D1 first observation -> global 1000, bucket 8192-65535 = 1000
    n=1; D2 share (20000/1000)/20.0 = 1.0 > 0.75 -> WORK, rate 1000,
    global stays 1000, bucket n=2; S1 share (2000/1000)/0.2 = 10.0 ->
    WORK, rate 10000, global 0.8*1000+0.2*10000 = 2800, bucket
    1024-8191 = 10000 n=1; S2 share (2000/2800)/0.2 = 3.57 -> WORK,
    rate 10000, global 0.8*2800+0.2*10000 = 4240, bucket n=2.
    Reads: shallow w = 2/10 -> 0.2*10000+0.8*4240 = 5392; deep w = 2/10
    -> 0.2*1000+0.8*4240 = 3592. br.prefill = work/rate (floor 0):
    shallow 2000/5392 ~= 0.37s, deep 20000/3592 ~= 5.57s - each prompt
    priced at the rate its own depth earned. Seed-only pricing (1000)
    would say 2.0s and 20.0s for the same two jobs.

    Note on order: fed AFTER a fast global rate, a 10x-slower deep
    sample reads as floor evidence (share < 0.5 - the fixed cost eats
    the time, which is honest) and never teaches the deep bucket. Deep
    evidence first keeps every sample in the WORK band. A shallow-first
    feed converges too, just through a milder spread."""
    st = _loaded(mk_state("a", seed_prefill_tps=1000))
    r = mk_router({"a": st}, tmp_path)
    for _ in range(2):
        r.learner.record_request("a", prompt_tokens=20000, output_tokens=32,
                                 prefill_s=20.0, decode_s=0.32)  # 1000 tok/s
    for _ in range(2):
        r.learner.record_request("a", prompt_tokens=2000, output_tokens=32,
                                 prefill_s=0.2, decode_s=0.32)   # 10000 tok/s
    assert r.learner.get("a").prefill_tps == pytest.approx(4240.0)

    job = mk_job("j", out=10)
    job.input_tokens = 2000
    br_shallow = r._backend_eta(st, job)
    job.input_tokens = 20000
    br_deep = r._backend_eta(st, job)

    assert br_shallow.prefill == pytest.approx(2000 / 5392.0)   # ~0.371s
    assert br_deep.prefill == pytest.approx(20000 / 3592.0)     # ~5.568s
    # seed-only pricing would be 2.0s / 20.0s: learning moved both, and
    # each moved to ITS depth's rate (per-token seconds differ by depth)
    assert br_shallow.prefill < 2.0
    assert br_deep.prefill < 20.0
    assert br_shallow.prefill / 2000 < br_deep.prefill / 20000
    # formula invariants hold under depth pricing: floor 0 reproduces the
    # pure work term (the floor re-add and undiscounted-deadline rules are
    # covered by the 0.6.5 tests above and are untouched here)
    assert br_shallow.cache_discount == 0.0
    assert br_shallow.total == pytest.approx(br_shallow.prefill + br_shallow.decode)