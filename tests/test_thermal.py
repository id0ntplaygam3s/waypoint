"""GPU thermal guard (wp/thermal.py): temperature parsing, the hysteresis
latch, and the fail-safe rules - unknown never engages, silence never
releases, and a manual disable is never touched by the guard. The last
section drives a live Waypoint server against fake engines (hold, failover,
release) plus the admin PATCH door rule."""
import asyncio
import json
import time

import httpx
import pytest

from conftest import mk_state
from wp.config import Backend, Config, Settings
from wp.server import hash_password
from wp.thermal import (TEMP_MAX_C, ThermalGuard, parse_temp,
                        temp_source_url)


# ---------- parsing ----------

def test_parse_temp_strata_shape():
    """The live-fleet shape: Strata 0.2.x /metrics reports hardware.gpu_temp."""
    assert parse_temp({"hardware": {"gpu_temp": 46}}) == 46.0


def test_parse_temp_flat_shapes_and_bare_number():
    assert parse_temp({"temperature": 55}) == 55.0
    assert parse_temp({"gpu_temp": 55.5}) == 55.5
    assert parse_temp({"temp_c": 60}) == 60.0
    assert parse_temp(72) == 72.0            # a bare reading is fine
    assert parse_temp(0) == 0.0


def test_parse_temp_junk_is_no_reading():
    """Junk must parse to None - never a verdict. Bools are not numbers,
    out-of-plausible-range values are sensor noise or a mis-parsed field,
    and shapes we do not recognise stay unreadable."""
    assert parse_temp(None) is None
    assert parse_temp("hot") is None
    assert parse_temp({}) is None
    assert parse_temp({"hardware": {}}) is None
    assert parse_temp({"hardware": "yes"}) is None
    assert parse_temp({"gpu_temp": True}) is None       # bool is not a number
    assert parse_temp(5000) is None                     # sensor noise
    assert parse_temp(-100) is None
    assert parse_temp({"gpu_temp": TEMP_MAX_C + 1}) is None
    assert parse_temp([46]) is None


def test_temp_source_url_explicit_wins_and_default_is_metrics():
    st = mk_state("a")
    assert temp_source_url(st) == "http://a.test/metrics"   # /v1 stripped
    st.backend.temp_url = "http://elsewhere.test/temp"
    assert temp_source_url(st) == "http://elsewhere.test/temp"


# ---------- the latch ----------

def mk_guarded(bid="a", **kw):
    return mk_state(bid, thermal_guard=True, **kw)


def test_hysteresis_engage_hold_release():
    """Engage at/above disable, hold position in the dead band, release at
   / below resume - a single noisy reading must not flip routing twice."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded()
    g._apply(st, 89.9)                       # just below: no engage
    assert not st.thermal_hold
    g._apply(st, 90.0)                       # at the threshold: engage
    assert st.thermal_hold
    g._apply(st, 75.0)                       # dead band: stays held
    assert st.thermal_hold
    g._apply(st, 70.1)                       # still above resume: held
    assert st.thermal_hold
    g._apply(st, 70.0)                       # at resume: release
    assert not st.thermal_hold
    g._apply(st, 85.0)                       # dead band while released:
    assert not st.thermal_hold               # stays out (no re-engage < 90)
    g._apply(st, 91.0)                       # hot again: engage again
    assert st.thermal_hold


def test_on_change_fires_only_on_transitions():
    events = []
    g = ThermalGuard({}, interval=20.0,
                     on_change=lambda bid, held, t: events.append((bid, held, t)))
    st = mk_guarded()
    g._apply(st, 95.0)                       # engage
    g._apply(st, 96.0)                       # still held: no event
    g._apply(st, 60.0)                       # release
    g._apply(st, 55.0)                       # still released: no event
    assert events == [("a", True, 95.0), ("a", False, 60.0)]


def test_custom_thresholds():
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded(thermal_disable_c=80.0, thermal_resume_c=60.0)
    g._apply(st, 80.0)
    assert st.thermal_hold
    g._apply(st, 60.0)
    assert not st.thermal_hold


# ---------- fail-safe rules ----------

class _StubClient:
    """Minimal httpx-shaped stub: queued (status, body) replies per call."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def get(self, url, headers=None):
        self.calls.append((url, headers))
        status, body = self.replies.pop(0) if self.replies else (200, None)
        if isinstance(body, Exception):
            raise body
        if body is None:
            return httpx.Response(status, text="not json")
        return httpx.Response(status, json=body)


async def _poll_with(guard, st, *replies):
    guard._client = _StubClient(*replies)
    await guard._poll(st)


async def test_unknown_readings_never_engage():
    """A misconfigured source (401, Prometheus text, junk body) must not
    take a box out of rotation: no plausible reading, no verdict."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded()
    await _poll_with(g, st,
                     (401, {"error": "no"}),          # wrong key
                     (200, "gpu_temp 46"),            # Prometheus text -> json() raises
                     (200, {"hardware": {}}),         # shape not recognised
                     (httpx.ConnectError, None))      # dead box
    assert st.thermal_hold is False
    assert st.temp_c is None


async def test_hold_releases_only_on_a_proven_cool_reading():
    """Silence must not release a protective hold: if readings stop after
    an engage, the box stays out until a real cool reading arrives."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded()
    await _poll_with(g, st, (200, {"hardware": {"gpu_temp": 95.0}}))
    assert st.thermal_hold and st.temp_c == 95.0
    await _poll_with(g, st, (500, None), (httpx.ConnectError, None))
    assert st.thermal_hold, "hold must survive unreadable polls"
    assert st.temp_c == 95.0, "last reading kept for display"
    await _poll_with(g, st, (200, {"hardware": {"gpu_temp": 65.0}}))
    assert not st.thermal_hold and st.temp_c == 65.0


async def test_poll_sends_the_backend_key_as_bearer():
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded(api_key="sekrit")
    await _poll_with(g, st, (200, {"hardware": {"gpu_temp": 50.0}}))
    url, headers = g._client.calls[0]
    assert url == "http://a.test/metrics"
    assert headers == {"Authorization": "Bearer sekrit"}


def test_pollable_filter_skips_manual_disable_and_offline():
    """The user's enabled=False wins (a maintenance box stays out no matter
    what its temperature says), and a dead box is not polled. Guard status
    does not gate the poll (0.6.8): temps are a fleet-wide display fact."""
    from wp.backends import State
    g = ThermalGuard({}, interval=20.0)
    hot_off = mk_guarded("off", enabled=False)
    dead = mk_guarded("dead")
    dead.state = State.OFFLINE
    quiet = mk_guarded("quiet")
    plain = mk_state("plain")                  # guard off: still polled
    g.states = {"off": hot_off, "dead": dead, "quiet": quiet, "plain": plain}
    assert [st.id for st in g._pollable()] == ["quiet", "plain"]


async def test_unguarded_backend_is_display_only():
    """0.6.8: every backend is polled, but only an opt-in guard may act on
    a reading - an unguarded box reads 95C and routing never hears about
    it, not even via the default thresholds."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_state("plain")                     # thermal_guard=False
    await _poll_with(g, st, (200, {"hardware": {"gpu_temp": 95.0}}))
    assert st.temp_c == 95.0                   # published for display
    assert st.thermal_hold is False
    g._apply(st, 95.0)                         # and the latch stays out
    assert st.thermal_hold is False


# ---------- config door ----------

def test_resume_must_be_below_disable():
    """Hysteresis needs a real gap; a resume at/above the disable threshold
    would oscillate the latch on every reading."""
    with pytest.raises(ValueError, match="thermal_resume_c"):
        Backend(id="x", name="x", base_url="http://x/v1",
                thermal_guard=True, thermal_disable_c=80.0,
                thermal_resume_c=80.0)
    with pytest.raises(ValueError, match="thermal_resume_c"):
        Backend(id="x", name="x", base_url="http://x/v1",
                thermal_resume_c=95.0)         # default disable is 90
    # defaults are a valid gap; custom valid values pass
    Backend(id="x", name="x", base_url="http://x/v1")
    Backend(id="x", name="x", base_url="http://x/v1",
            thermal_disable_c=85.0, thermal_resume_c=65.0)


# ---------- end-to-end: the guard inside a live server ----------

API_KEY = "test-key-123456"
ADMIN_PW = "open-sesame-42"
MODEL = "fake-model"


def _make_cfg(handles, **settings_kw):
    """Two-box style config over fake engines; every backend guarded."""
    s = Settings(api_keys=[API_KEY], default_model=MODEL, probe_interval_s=0.3,
                 probe_timeout_s=0.9, thermal_interval_s=0.2,
                 admin_password_hash=hash_password(ADMIN_PW))
    for k, v in settings_kw.items():
        setattr(s, k, v)
    backends = [
        Backend(id=bid, name=bid, base_url=handle.base_url + "/v1",
                models=[MODEL], slots=1, seed_decode_tps=tps,
                seed_prefill_tps=2000, thermal_guard=True)
        for (bid, handle, tps) in handles
    ]
    return Config(settings=s, backends=backends)


def _client(base):
    return httpx.AsyncClient(trust_env=False, timeout=15, base_url=base)


def _chat():
    return {"model": MODEL, "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]}


async def _wait_status(c, bid, predicate, timeout=6.0):
    """Poll /_status until the backend entry satisfies predicate."""
    deadline = time.time() + timeout
    entry = {}
    while time.time() < deadline:
        entry = (await c.get("/_status")).json()["backends"][bid]
        if predicate(entry):
            return entry
        await asyncio.sleep(0.05)
    raise AssertionError(f"thermal condition never reached for {bid}: {entry}")


async def test_e2e_hot_box_holds_out_failover_and_release(
        fake_launcher, waypoint_launcher, tmp_path):
    """The whole point, end to end: the fast box ramps to 95C, the guard
    latches it out (a health strike it is NOT), traffic fails over to the
    slow box, and a proven cool reading puts the fast box back."""
    hot = fake_launcher(decode_tps=1000)
    cool = fake_launcher(decode_tps=10)
    cfg = _make_cfg([("hot", hot, 1000), ("cool", cool, 10)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    hdrs = {"Authorization": f"Bearer {API_KEY}"}
    async with _client(base) as c:
        # baseline: the fast box takes the work
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "hot"

        # ramp to 95C (disable threshold 90): the guard latches
        await hot.lever(c, gpu_temp=95)
        b = await _wait_status(c, "hot", lambda e: e["thermal_hold"])
        assert b["temp_c"] == 95.0
        assert b["state"] != "offline", "hold is not a health strike"

        # traffic fails over while the box is still hot
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "cool"

        # cool to 65C (resume threshold 70): released, fast box takes over
        await hot.lever(c, gpu_temp=65)
        b = await _wait_status(c, "hot", lambda e: not e["thermal_hold"])
        assert b["temp_c"] == 65.0
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "hot"


async def test_e2e_guard_off_by_default_never_engages(
        fake_launcher, waypoint_launcher, tmp_path):
    """Opt-in means opt-in: with thermal_guard=False a 95C reading is just
    a number - published for display (0.6.8), but no hold, no routing
    change."""
    hot = fake_launcher(decode_tps=1000)
    cfg = _make_cfg([("hot", hot, 1000)])
    cfg.backends[0].thermal_guard = False
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    hdrs = {"Authorization": f"Bearer {API_KEY}"}
    async with _client(base) as c:
        await hot.lever(c, gpu_temp=95)
        await asyncio.sleep(0.7)          # several poll cycles at 0.2s
        st = (await c.get("/_status")).json()["backends"]["hot"]
        assert st["thermal_hold"] is False
        assert st["temp_c"] == 95.0       # display-only reading
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        assert r.headers["x-waypoint-backend"] == "hot"


async def test_e2e_guard_off_releases_an_existing_hold(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.6.8: switching the guard off releases a stranded hold - with no
    limit set there is nothing to enforce, and the box must not stay out
    of routing until someone re-enables the guard and waits for a cool
    reading."""
    hot = fake_launcher(decode_tps=1000)
    cfg = _make_cfg([("hot", hot, 1000)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    hdrs = {"Authorization": f"Bearer {API_KEY}"}
    async with _client(base) as c:
        # ramp to 95C: the guard latches the box out
        await hot.lever(c, gpu_temp=95)
        b = await _wait_status(c, "hot", lambda e: e["thermal_hold"])
        assert b["temp_c"] == 95.0

        # the admin turns the guard off: the hold must release at once
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        r = await c.patch("/admin/api/backends/hot",
                          json={"thermal_guard": False},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        b = await _wait_status(c, "hot", lambda e: not e["thermal_hold"])
        assert b["temp_c"] == 95.0        # still hot - display keeps truth

        # ...and the box takes traffic again
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "hot"


async def test_e2e_admin_patch_door_rule(fake_launcher, waypoint_launcher,
                                         tmp_path):
    """PATCH mutates in place, so the constructor's cross-field rule needs
    its door check here: resume at/above disable is a 400 (nothing applied),
    a valid pair applies and persists."""
    hot = fake_launcher()
    cfg = _make_cfg([("hot", hot, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]

        # resume above the (default 90) disable: refused
        r = await c.patch("/admin/api/backends/hot",
                          json={"thermal_resume_c": 95},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 400 and "thermal_resume_c" in r.json()["error"]
        # ...and so is lowering disable below the (default 70) resume
        r = await c.patch("/admin/api/backends/hot",
                          json={"thermal_disable_c": 60},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 400
        # refused PATCHes must not have touched memory or disk
        assert appobj.config.backend("hot").thermal_resume_c == 70.0
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        hb = next(b for b in on_disk["backends"] if b["id"] == "hot")
        assert hb["thermal_resume_c"] == 70.0

        # a valid pair applies and persists
        r = await c.patch("/admin/api/backends/hot",
                          json={"thermal_disable_c": 85, "thermal_resume_c": 65},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        assert appobj.config.backend("hot").thermal_disable_c == 85
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        hb = next(b for b in on_disk["backends"] if b["id"] == "hot")
        assert hb["thermal_disable_c"] == 85 and hb["thermal_resume_c"] == 65