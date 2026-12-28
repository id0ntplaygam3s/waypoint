"""Prober (wp/backends.py): state detection, strike counting, the <=2 s
dead-machine rule, adaptive pacing (fast when busy/suspect, slow when quiet),
passive failure marking, non-waking contract.

Runs against real fake engines over local HTTP (same-process levers).
"""
import asyncio
import time

import pytest

from conftest import mk_state
from wp.backends import InFlightHandle, Prober, State


def _mk(url: str, bid: str = "b", **kw):
    st = mk_state(bid, base_url=url + "/v1", **kw)
    st.state = State.UNKNOWN
    return st


async def _wait_until(pred, timeout=5.0, step=0.02):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        await asyncio.sleep(step)
    return False


@pytest.fixture
async def probe_client():
    import httpx
    async with httpx.AsyncClient(trust_env=False, timeout=10) as c:
        yield c


async def test_detects_loaded_idle_loading(fake_launcher, probe_client):
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await h.lever(probe_client, load=False)
        assert await _wait_until(lambda: st.state == State.ONLINE_IDLE)
        h.engine.loading_until = time.time() + 5     # mid-load window
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADING)
        assert st.last_latency_ms > 0
    finally:
        await p.stop()


async def test_strikes_then_offline(fake_launcher, probe_client):
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await h.lever(probe_client, offline=True)     # health -> 503
        assert await _wait_until(lambda: st.state == State.OFFLINE)
        assert st.failures >= 2
        assert st.last_error
    finally:
        await p.stop()


async def test_failure_counter_capped(fake_launcher, probe_client):
    """A dead box is re-probed every interval, so the consecutive-failure
    counter must stop at the cap instead of stacking up five figures during
    a long outage (routing only compares against strikes anyway) — and a
    success must still reset it to 0."""
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=0.05, timeout=0.5, strikes=2)
    assert p.fail_cap == 99
    # the cap can never mask the offline threshold, however high strikes go
    assert Prober({}, strikes=200).fail_cap == 201
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await h.lever(probe_client, offline=True)      # health -> 503
        st.failures = p.fail_cap - 1                   # seed AFTER the flip:
        # a healthy probe in between would reset the counter to 0
        assert await _wait_until(lambda: st.failures >= p.fail_cap)
        await asyncio.sleep(0.3)                       # ~6 more probe cycles
        assert st.failures == p.fail_cap               # stops at the cap
        assert st.state == State.OFFLINE
    finally:
        await p.stop()


def test_passive_failure_counter_capped():
    """The proxy's server-error path increments too — same cap."""
    st = mk_state("b", base_url="http://x/v1")
    p = Prober({"b": st}, interval=1, strikes=2)
    st.failures = p.fail_cap
    p.note_request_failure("b", "HTTP 500 from engine")
    assert st.failures == p.fail_cap


async def test_dead_machine_detected_within_2s(fake_launcher, probe_client):
    """Approved rule: a machine that accepts connections but never answers
    (black hole) must be marked offline in <= 2 s with production-shaped
    probe settings (interval 0.5, timeout 0.9, 2 strikes)."""
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=0.5, timeout=0.9, strikes=2)
    p.start()
    t0 = time.time()
    try:
        await h.lever(probe_client, stall=True)
        assert await _wait_until(lambda: st.state == State.OFFLINE, timeout=5), \
            "stalled backend never marked offline"
        assert time.time() - t0 <= 2.0, \
            f"black-hole detection took {time.time() - t0:.2f}s (> 2 s rule)"
    finally:
        await p.stop()


async def test_passive_connect_failure_offlines_immediately(fake_launcher):
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=60, timeout=0.9, strikes=2)  # probes never fire
    p.start()
    try:
        p.note_request_failure("b", "ConnectError: [Errno 111] connection refused")
        assert st.state == State.OFFLINE
        assert st.failures >= 2
    finally:
        await p.stop()


async def test_passive_http_error_needs_extra_strike(fake_launcher):
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=60, timeout=0.9, strikes=2)
    p.start()
    try:
        p.note_request_failure("b", "HTTPError: 500 from upstream")
        assert st.state != State.OFFLINE          # probe should confirm first
        p.note_request_failure("b", "HTTPError: 500 from upstream")
        assert st.state == State.OFFLINE
    finally:
        await p.stop()


async def test_success_recovers_offline(fake_launcher):
    h = fake_launcher()
    st = _mk(h.base_url)
    st.state = State.OFFLINE
    st.failures = 5
    p = Prober({"b": st}, interval=60, timeout=0.9, strikes=2)
    p.start()
    try:
        p.note_success("b")
        assert st.state == State.ONLINE_LOADED
        assert st.failures == 0
    finally:
        await p.stop()


async def test_state_change_callback_async_is_awaited(fake_launcher):
    """App wires an async callback; transitions must actually be delivered
    (not fire-and-forget coroutines)."""
    h = fake_launcher()
    st = _mk(h.base_url)
    seen = []

    async def on_event(bid, old, new):
        seen.append((bid, old, new))

    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2, on_event=on_event)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await asyncio.sleep(0.05)
        assert ("b", State.UNKNOWN, State.ONLINE_LOADED) in seen, \
            f"async on_event never delivered: {seen}"
    finally:
        await p.stop()


async def test_disabled_backend_not_probed(fake_launcher):
    """Disabled backends are never polled, and report 'disabled' instead of
    keeping their last live state (a box switched off while unhealthy would
    otherwise stay red 'offline' forever)."""
    h = fake_launcher()
    st = _mk(h.base_url)
    st.state = State.OFFLINE               # stale state from before the switch-off
    st.backend.enabled = False
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2)
    p.start()
    try:
        await asyncio.sleep(0.4)
        assert st.state == State.DISABLED, "disabled must be reported, not the last live state"
        assert st.failures == 0
        assert h.engine.health_hits == 0, "disabled backend must not be polled"
    finally:
        await p.stop()


async def test_probes_never_wake_the_model(fake_launcher, probe_client):
    """Non-waking contract: repeated /health polls must not load the model."""
    h = fake_launcher(start_loaded=False, cold_load_s=30)
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_IDLE)
        await asyncio.sleep(0.4)
        snap = await h.state(probe_client)
        assert snap["loaded"] is False
        assert snap["load_count"] == 0, "probe woke the engine!"
    finally:
        await p.stop()


# ---------- adaptive pacing ----------
# idle_interval set => quiet backends (healthy + idle + nothing in flight) are
# polled at the slow pace; everything else keeps the fast cadence.


async def test_idle_healthy_backend_paced_slowly(fake_launcher, probe_client):
    """A quiet backend must not be hammered at the fast cadence: in a 1.2 s
    window with idle_interval=1.0 we expect 1-3 probes, not ~12."""
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2, idle_interval=1.0)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        before = (await h.state(probe_client))["health_hits"]
        await asyncio.sleep(1.2)
        after = (await h.state(probe_client))["health_hits"]
        got = after - before
        assert 1 <= got <= 3, f"expected slow pacing, got {got} probes in 1.2 s"
        assert st.state == State.ONLINE_LOADED  # still probed, not abandoned
    finally:
        await p.stop()


async def test_busy_backend_keeps_fast_pace(fake_launcher, probe_client):
    """A backend with in-flight requests is never slow-paced, however healthy:
    0.5 s window at interval=0.1 must show ~5 probes, not the 0 of a 2 s pace."""
    h = fake_launcher()
    st = _mk(h.base_url)
    st.active.append(InFlightHandle(rid="r1", dispatched_at=time.time(), eta_total_s=5.0))
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2, idle_interval=2.0)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        before = (await h.state(probe_client))["health_hits"]
        await asyncio.sleep(0.5)
        after = (await h.state(probe_client))["health_hits"]
        got = after - before
        assert got >= 3, f"busy backend was slow-paced: {got} probes in 0.5 s"
    finally:
        st.active.clear()
        await p.stop()


async def test_first_probe_failure_jumps_back_to_fast_pace(fake_launcher, probe_client):
    """Once a slow-paced backend fails one probe, strike 2 must land at the
    fast cadence (~0.1 s later), not a full idle_interval (3 s) later."""
    h = fake_launcher()
    st = _mk(h.base_url)
    p = Prober({"b": st}, interval=0.1, timeout=0.3, strikes=2, idle_interval=3.0)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await h.lever(probe_client, offline=True)  # /health -> 503
        assert await _wait_until(lambda: st.failures >= 1, timeout=6), \
            "no probe failure observed"
        t_first = time.time()
        assert await _wait_until(lambda: st.state == State.OFFLINE, timeout=3), \
            "backend never marked offline"
        dt = time.time() - t_first
        assert dt <= 1.0, f"second strike took {dt:.2f}s - pace never jumped back to fast"
    finally:
        await p.stop()


# ---------- cold-load timing (prober as teacher) ----------


async def test_prober_times_external_wake(fake_launcher, probe_client):
    """An idle->loaded transition the prober observes but did not cause
    (external client woke the engine) is timed and reported."""
    h = fake_launcher()
    st = _mk(h.base_url)
    got = []
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2,
               on_cold_load=lambda bid, s, m: got.append((bid, s, m)))
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await h.lever(probe_client, load=False)
        assert await _wait_until(lambda: st.state == State.ONLINE_IDLE)
        # simulate an external wake: 0.6 s of loading, then loaded
        h.engine.loaded = True
        h.engine.loading_until = time.time() + 0.6
        assert await _wait_until(lambda: len(got) == 1, timeout=3), \
            f"wake never timed: {got}"
        bid, load_s, model = got[0]
        assert bid == "b"
        # the fake engine names its resident model on /health, so the
        # wake observation carries the wire id for per-model attribution
        assert model == "fake-model"
        # true window 0.6 s; over-estimate bounded by one probe interval
        assert 0.4 <= load_s <= 1.5, f"measured {load_s}s vs true 0.6s"
    finally:
        await p.stop()


def test_wake_timing_discriminators():
    """Flaps and proxy-dispatched wakes must not be recorded. Gap
    invalidation (outage, disablement) is driven through the real probe
    path in the tests below - the teacher never sees OFFLINE/UNKNOWN
    itself (it only runs on probe success)."""
    st = mk_state("b")
    got = []
    p = Prober({"b": st}, on_cold_load=lambda bid, s, m: got.append((bid, s, m)))

    # proxy-dispatched wake (in-flight handle present): the proxy attributes
    # it precisely from request timing, so the prober must not double-count
    st.active.append(InFlightHandle(rid="r1", dispatched_at=time.time(),
                                    eta_total_s=5.0))
    p._note_load_window(st, State.ONLINE_IDLE)
    p._idle_at["b"] -= 5.0
    p._note_load_window(st, State.ONLINE_LOADED)
    assert got == [], "proxy-dispatched wake double-counted"
    st.active.clear()

    # sub-threshold transition: state flap, not a wake
    p._note_load_window(st, State.ONLINE_IDLE)
    p._idle_at["b"] -= 0.05
    p._note_load_window(st, State.ONLINE_LOADED)
    assert got == [], "state flap recorded as a wake"

    # loaded with no prior idle observation: nothing to time
    p._note_load_window(st, State.ONLINE_LOADED)
    assert got == []

    # mid-load (LOADING) keeps the window open until LOADED lands
    p._note_load_window(st, State.ONLINE_IDLE)
    p._idle_at["b"] -= 5.0
    p._note_load_window(st, State.ONLINE_LOADING)
    p._note_load_window(st, State.ONLINE_LOADED)
    assert len(got) == 1 and 4.5 <= got[0][1] <= 6.0


async def test_outage_does_not_poison_wake_window(fake_launcher, probe_client):
    """A backend that goes down while IDLE-stamped and comes back loaded
    must not teach a cold load spanning the outage: any failed probe
    breaks wake-window continuity, so the return records nothing - and a
    later clean wake still does (the teacher must survive its own
    conservatism)."""
    h = fake_launcher()
    st = _mk(h.base_url)
    got = []
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2,
               on_cold_load=lambda bid, s, m: got.append((bid, s, m)))
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        # engine drains: the prober stamps the wake window
        await h.lever(probe_client, load=False)
        assert await _wait_until(lambda: st.state == State.ONLINE_IDLE)
        # outage well past the minimum observation threshold
        await h.lever(probe_client, offline=True)
        assert await _wait_until(lambda: st.state == State.OFFLINE)
        await asyncio.sleep(0.5)
        # box returns with the engine loaded: nothing may be recorded
        await h.lever(probe_client, offline=False)
        await h.lever(probe_client, load=True)
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await asyncio.sleep(0.3)
        assert got == [], f"wake across an outage recorded: {got}"
        # teacher still works: a clean wake after the outage is timed
        await h.lever(probe_client, load=False)
        assert await _wait_until(lambda: st.state == State.ONLINE_IDLE)
        h.engine.loaded = True
        h.engine.loading_until = time.time() + 0.6
        assert await _wait_until(lambda: len(got) == 1, timeout=3), \
            f"clean wake after outage never timed: {got}"
    finally:
        await p.stop()


async def test_disable_breaks_wake_window(fake_launcher, probe_client):
    """Disabling a backend while IDLE-stamped must not let a later
    re-enable time a wake across the disabled period: the engine is
    unobserved while disabled, so the window is invalid on re-enable."""
    h = fake_launcher()
    st = _mk(h.base_url)
    got = []
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2,
               on_cold_load=lambda bid, s, m: got.append((bid, s, m)))
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await h.lever(probe_client, load=False)
        assert await _wait_until(lambda: st.state == State.ONLINE_IDLE)
        st.backend.enabled = False
        assert await _wait_until(lambda: st.state == State.DISABLED)
        await asyncio.sleep(0.5)
        st.backend.enabled = True
        await h.lever(probe_client, load=True)
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        await asyncio.sleep(0.3)
        assert got == [], f"wake across a disabled gap recorded: {got}"
    finally:
        await p.stop()


async def test_connection_failure_breaks_wake_window(fake_launcher, probe_client):
    """A connection-level request failure takes the backend offline ahead of
    the probe clock; the engine may reload unseen during that gap, so the
    wake stamp must not survive it. The engine here stays up (probes keep
    succeeding) and goes from loading straight to loaded, so no idle
    observation re-stamps the window: the return must record nothing. A
    server-side error (500 etc) is the opposite case - the engine answered,
    probes keep observing - and deliberately does NOT break the window."""
    h = fake_launcher()
    st = _mk(h.base_url)
    got = []
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2,
               on_cold_load=lambda bid, s, m: got.append((bid, s, m)))
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        # engine drains: the prober stamps the wake window
        await h.lever(probe_client, load=False)
        assert await _wait_until(lambda: st.state == State.ONLINE_IDLE)
        # engine starts loading again; the teacher ignores LOADING, so the
        # stamp stays. Mid-load the proxy's request to this backend is
        # refused at connect level: immediate OFFLINE, beating the probe
        # clock - the window must break here too.
        h.engine.loaded = True
        h.engine.loading_until = time.time() + 1.0
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADING)
        p.note_request_failure("b", "ConnectionRefusedError: connect refused")
        assert st.state == State.OFFLINE
        # the load completes while the engine stays up: probes succeed and
        # see LOADED; nothing may be recorded across the connection failure
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED,
                                 timeout=3)
        await asyncio.sleep(0.3)
        assert got == [], f"wake across a connection failure recorded: {got}"
    finally:
        await p.stop()


# ---------- config sync: engine-reported facts ----------


async def test_health_facts_ingested_into_observed_and_detected(fake_launcher,
                                                                tmp_path):
    """Facts the engine reports on /health land in st.observed (display) and,
    when a Detected store is wired, the routing-relevant AUTO subset
    (max_context, vision, idle_unload_s) also feeds detection - persisted
    like any discovery. Display facts (model id, load time) stay out of
    the store; fields the engine does not report keep their config value."""
    from wp.discovery import Detected
    h = fake_launcher(images=True, idle_unload=1500.0, load_time_s=30.0)
    st = _mk(h.base_url, vision=False)      # config still says: no vision
    det = Detected(str(tmp_path / "detected.db"))
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2, detected=det)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED)
        assert await _wait_until(lambda: st.observed.get("vision") is True), \
            "health facts never ingested"
        assert st.observed["max_context"] == 131072
        assert st.observed["model"] == "fake-model"
        assert st.observed["idle_unload_s"] == 1500.0   # direct field wins
        assert st.observed["load_time_s"] == 30.0
        # the routing-relevant subset ALSO feeds the detected store
        assert await _wait_until(lambda: det.get("b").get("vision") is True), \
            "health facts never reached the detected store"
        got = det.get("b")
        assert got["max_context"] == 131072
        assert got["idle_unload_s"] == 1500.0
        assert "model" not in got and "load_time_s" not in got
        assert st.backend.tools is True            # not reported -> config
    finally:
        await p.stop()
        det.close()


def test_note_health_discriminators():
    """Absent or garbage values must not pollute observed; inference works."""
    st = mk_state("b")
    p = Prober({"b": st})

    # absent keys leave config fallbacks intact
    p._note_health(st, {"status": "ok"})
    assert st.observed == {}

    # 0.7.1: the service string is captured verbatim - display-time family
    # resolution reads it from here; empty and non-string values are not
    p._note_health(st, {"service": "strata"})
    assert st.observed["service"] == "strata"
    p._note_health(st, {"service": ""})
    p._note_health(st, {"service": 42})
    assert st.observed["service"] == "strata"      # last non-empty wins

    # bools are not numbers; unload_after_s alone cannot infer a window
    p._note_health(st, {"max_context": True, "idle_unload": -5,
                        "unload_after_s": 100})
    assert "max_context" not in st.observed
    assert "idle_unload_s" not in st.observed

    # inference: unload_after_s - load_time_s
    p._note_health(st, {"unload_after_s": 1800, "load_time_s": 300})
    assert st.observed["idle_unload_s"] == 1500.0

    # a directly-reported window overrides the inference
    p._note_health(st, {"idle_unload": 900, "unload_after_s": 1800,
                        "load_time_s": 300})
    assert st.observed["idle_unload_s"] == 900.0

    # non-string model / non-bool images are ignored
    p._note_health(st, {"model": 42, "images": "yes"})
    assert "model" not in st.observed
    assert "vision" not in st.observed


def test_note_health_residency():
    """0.8.3: a \"loaded\" key flips residency_known; the resident model is
    tracked only while loaded. Engines without load-state reporting keep
    warm pricing (residency_known stays False)."""
    st = mk_state("b")
    p = Prober({"b": st})

    # stock llama.cpp shape: no load-state keys at all
    p._note_health(st, {"status": "ok"})
    assert not st.residency_known
    assert st.loaded_model is None

    # loaded engine naming the resident model
    p._note_health(st, {"loaded": True, "model": "aaa"})
    assert st.residency_known and st.loaded_model == "aaa"

    # mid-swap: engine loaded but does not name the model yet
    p._note_health(st, {"loaded": True})
    assert st.residency_known and st.loaded_model is None

    # engine reports a different resident model (swap in progress or done)
    p._note_health(st, {"loaded": True, "model": "bbb"})
    assert st.loaded_model == "bbb"

    # unloaded: residency stays known but nothing is resident
    p._note_health(st, {"loaded": False, "model": "bbb"})
    assert st.residency_known and st.loaded_model is None


# ---------- stock-engine health bodies (no load-state keys) ----------


def test_state_from_health_without_load_keys():
    """Engines that do not report load state (stock llama.cpp answers plain
    {"status":"ok"} - verified against b13595) must count as LOADED, not
    IDLE: reporting them idle forever charges a phantom cold load on every
    dispatch. Explicit loaded/loading keys still win."""
    f = Prober._state_from_health
    # stock llama.cpp /health shape
    assert f({"status": "ok"}) == State.ONLINE_LOADED
    assert f({}) == State.ONLINE_LOADED
    # explicit reporting is respected
    assert f({"loading": True}) == State.ONLINE_LOADING
    assert f({"loading": True, "loaded": False}) == State.ONLINE_LOADING
    assert f({"loaded": True}) == State.ONLINE_LOADED
    assert f({"loaded": False}) == State.ONLINE_IDLE
    assert f({"status": "ok", "loaded": False}) == State.ONLINE_IDLE


async def test_stock_health_backend_not_phantom_cold(fake_launcher, probe_client, tmp_path):
    """Regression (0.3.3): a backend whose /health carries no load-state
    keys is probed to ONLINE_LOADED with zero failures, and the router
    charges it no cold-load wait even with a seed configured."""
    from conftest import mk_router
    h = fake_launcher(bare_health=True)
    st = _mk(h.base_url, seed_cold_load_s=30.0)   # worst case: big cold prior
    p = Prober({"b": st}, interval=0.1, timeout=0.5, strikes=2)
    p.start()
    try:
        assert await _wait_until(lambda: st.state == State.ONLINE_LOADED), \
            f"stock-health backend stuck at {st.state} (err={st.last_error})"
        assert st.failures == 0
        # routing impact: no phantom load_wait despite the 30 s seed
        router = mk_router({"b": st}, tmp_path)
        from conftest import mk_job
        br = router.best_backend(mk_job("r1"))
        assert br is not None and br.load_wait == 0.0, \
            f"phantom cold load charged: {br.reason}"
    finally:
        await p.stop()


def test_note_helpers_ignore_removed_backend():
    """Hunter finding B: the proxy reports outcomes for backends an admin may
    DELETE while the request is in flight - the helpers must ignore a missing
    state, not raise KeyError into the request handler (which turned a fully
    served completion into a bare 500)."""
    p = Prober({}, interval=0.1, timeout=0.5, strikes=2)
    p.note_request_failure("gone", "connect error")   # must not raise
    p.note_success("gone")                            # must not raise