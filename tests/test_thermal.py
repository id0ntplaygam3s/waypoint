"""GPU thermal guard (wp/thermal.py): temperature and hardware-fact
parsing, the hysteresis latch, and the fail-safe rules - unknown never
engages, silence never releases, and a manual disable is never touched
by the guard. The last section drives a live Waypoint server against fake
engines (hold, failover, release) plus the admin PATCH door rule."""
import asyncio
import json
import time

import httpx
import pytest

from conftest import mk_state
from wp.config import Backend, Config, Settings
from wp.server import hash_password
from wp.thermal import (TEMP_MAX_C, ThermalGuard, parse_hardware, parse_temp,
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


# ---------- hardware facts parsing (0.6.9) ----------

def test_parse_hardware_flat_shape():
    """Strata 0.1.x shape: flat scalars under hardware, gpu_count in
    hardware_static. Everything the fleet reports lands in the fact dict."""
    hw = parse_hardware({"hardware": {
        "gpu_temp": 46.0, "gpu_util": 12.5, "gpu_mem_used": 8 << 30,
        "gpu_mem_total": 16 << 30, "gpu_power": 55.0,
        "cpu": 23.4, "ram_used": 12 << 30, "ram_total": 64 << 30},
        "hardware_static": {"gpu_count": 1}})
    assert hw["temp_c"] == 46.0
    assert hw["gpus"] is None                    # no per-card detail
    assert hw["gpu_util"] == 12.5
    assert hw["vram_used"] == 8 << 30
    assert hw["vram_total"] == 16 << 30
    assert hw["power_w"] == 55.0
    assert hw["cpu_pct"] == 23.4
    assert hw["ram_used"] == 12 << 30
    assert hw["ram_total"] == 64 << 30
    assert hw["gpu_count"] == 1


def test_parse_hardware_array_shape_aggregates_like_the_engine():
    """Basalt 0.9 / Strata 0.2.x shape: per-card gpus[] array. The
    headline temp is the HOTTEST card (the guard must key on the worst
    case), util the mean, vram/power summed - the same aggregation
    Strata itself applies when it flattens."""
    body = {"hardware": {
        "gpus": [
            {"index": 0, "temp": 66, "util": 98, "mem_used": 15 << 30,
             "mem_total": 16 << 30, "power": 214.8},
            {"index": 1, "temp": 74, "util": 40, "mem_used": 5 << 30,
             "mem_total": 8 << 30, "power": 80.0},
        ],
        "cpu": 67.7, "ram_used": 45 << 30, "ram_total": 64 << 30},
        "hardware_static": {"gpu_count": 2}}
    hw = parse_hardware(body)
    assert hw["temp_c"] == 74.0                  # hottest, not first card
    assert hw["gpu_util"] == pytest.approx(69.0)
    assert hw["vram_used"] == 20 << 30
    assert hw["vram_total"] == 24 << 30
    assert hw["power_w"] == pytest.approx(294.8)
    assert [c["index"] for c in hw["gpus"]] == [0, 1]
    assert hw["gpus"][0]["temp_c"] == 66.0
    assert hw["gpus"][1]["vram_total"] == 8 << 30
    assert hw["cpu_pct"] == 67.7
    assert hw["gpu_count"] == 2


def test_parse_hardware_array_beats_flat_summaries():
    """0.2.x emits both shapes in one payload; per-card values win, and
    the array's own aggregation is not trusted over the cards."""
    body = {"hardware": {
        "gpu_temp": 50.0, "gpu_util": 10.0,
        "gpus": [{"index": 0, "temp": 66, "util": 98},
                 {"index": 1, "temp": 74, "util": 40}]}}
    hw = parse_hardware(body)
    assert hw["temp_c"] == 74.0                  # not the flat 50
    assert hw["gpu_util"] == pytest.approx(69.0)  # not the flat 10


def test_parse_hardware_junk_is_no_reading_field_by_field():
    """Same door-policy as parse_temp, per field: bools are not numbers,
    implausible values are noise, and an absent hardware block is None."""
    assert parse_hardware(None) is None
    assert parse_hardware({}) is None
    assert parse_hardware({"hardware": "yes"}) is None
    hw = parse_hardware({"hardware": {
        "gpu_temp": True, "cpu": 500, "ram_used": -1,
        "gpu_power": 1e9},
        "hardware_static": {"gpu_count": 0}})
    assert hw is not None                        # block exists, fields do not
    assert hw["temp_c"] is None
    assert hw["cpu_pct"] is None
    assert hw["ram_used"] is None
    assert hw["power_w"] is None
    assert hw["gpu_count"] is None               # 0 cards is not a count


def test_parse_hardware_array_junk_entries_are_skipped():
    hw = parse_hardware({"hardware": {"gpus": [
        {"index": 0, "temp": 200},               # implausible -> no temp
        "junk",                                   # not a card at all
        {"index": 1, "temp": 55, "util": 10, "mem_used": 1 << 30,
         "mem_total": 2 << 30, "power": 30},
    ]}})
    assert hw["temp_c"] == 55.0
    assert len(hw["gpus"]) == 2                  # the junk string is skipped
    assert hw["gpus"][0]["temp_c"] is None
    assert hw["gpus"][1]["vram_used"] == 1 << 30


def test_parse_hardware_pcie_per_card_shape():
    """0.8.13: PCIe link facts from the per-card array. The headline link
    is the SLOWEST card (same worst-case philosophy as the hottest temp),
    RX/TX summed; per-card detail keeps each card's own numbers as ints."""
    body = {"hardware": {"gpus": [
        {"index": 0, "pcie_gen_max": 4, "pcie_width": 16,
         "pcie_rx_mb": 120.0, "pcie_tx_mb": 45.5},
        {"index": 1, "pcie_gen_max": 3, "pcie_width": 8,
         "pcie_rx_mb": 30.0, "pcie_tx_mb": 12.0},
    ]}}
    hw = parse_hardware(body)
    assert hw["pcie_gen_max"] == 3               # slowest link headlines
    assert hw["pcie_width"] == 8
    assert hw["pcie_rx_mb"] == pytest.approx(150.0)
    assert hw["pcie_tx_mb"] == pytest.approx(57.5)
    assert hw["gpus"][0]["pcie_gen_max"] == 4
    assert isinstance(hw["gpus"][0]["pcie_gen_max"], int)
    assert hw["gpus"][1]["pcie_width"] == 8


def test_parse_hardware_pcie_flat_shape():
    """0.8.13: flat-shape engines (older Strata builds) prefix the same
    facts gpu_pcie_*; gen/width convert to int, rates stay float."""
    hw = parse_hardware({"hardware": {
        "gpu_pcie_gen_max": 3, "gpu_pcie_width": 8,
        "gpu_pcie_rx_mb": 12.5, "gpu_pcie_tx_mb": 3.0}})
    assert hw["pcie_gen_max"] == 3
    assert hw["pcie_width"] == 8
    assert hw["pcie_rx_mb"] == pytest.approx(12.5)
    assert hw["pcie_tx_mb"] == pytest.approx(3.0)


def test_parse_hardware_pcie_junk_is_no_reading():
    """Same door policy per field: bools and out-of-range links are noise;
    an engine reporting no PCIe facts leaves the fields None."""
    hw = parse_hardware({"hardware": {
        "gpu_pcie_gen_max": True, "gpu_pcie_width": 0,
        "gpu_pcie_rx_mb": 1e9}})
    assert hw["pcie_gen_max"] is None
    assert hw["pcie_width"] is None
    assert hw["pcie_rx_mb"] is None
    hw2 = parse_hardware({"hardware": {"gpu_temp": 50.0}})
    assert hw2["pcie_gen_max"] is None
    assert hw2["pcie_width"] is None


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


async def test_poll_custom_temp_url_bare_reading_still_works():
    """A custom temp_url may answer with a bare top-level reading and no
    hardware block (e.g. {"temperature": 55}): the poll must fall back to
    parse_temp for that shape - temp display and guard work, no hardware
    facts ride along."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded()
    st.backend.temp_url = "http://elsewhere.test/temp"
    await _poll_with(g, st, (200, {"temperature": 95.0}))
    assert st.temp_c == 95.0 and st.thermal_hold
    assert st.cpu_pct is None and st.gpus_detail is None   # no facts on that shape
    await _poll_with(g, st, (200, {"temperature": 65.0}))
    assert not st.thermal_hold and st.temp_c == 65.0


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


async def test_poll_extracts_facts_and_keys_guard_on_hottest_card():
    """0.6.9: one poll feeds both the display facts and the latch. On a
    multi-GPU box the guard must key on the HOTTEST card - an average or
    a first-card reading would under-report a hot box."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded(thermal_disable_c=70.0, thermal_resume_c=50.0)
    await _poll_with(g, st, (200, {"hardware": {
        "gpus": [{"index": 0, "temp": 66, "util": 98, "mem_used": 1 << 30,
                  "mem_total": 2 << 30, "power": 100.0},
                 {"index": 1, "temp": 71, "util": 40, "mem_used": 1 << 30,
                  "mem_total": 2 << 30, "power": 100.0}],
        "cpu": 33.0, "ram_used": 8 << 30, "ram_total": 32 << 30},
        "hardware_static": {"gpu_count": 2}}))
    assert st.temp_c == 71.0                     # hottest card drives the guard
    assert st.thermal_hold                       # 71 >= 70 disable threshold
    assert st.cpu_pct == 33.0
    assert st.ram_used == 8 << 30
    assert st.ram_total == 32 << 30
    assert st.vram_used == 2 << 30
    assert st.vram_total == 4 << 30
    assert st.power_w == 200.0
    assert st.gpu_util == pytest.approx(69.0)
    assert st.gpu_count == 2
    assert len(st.gpus_detail) == 2


async def test_poll_facts_are_a_snapshot_temp_is_not():
    """Display facts follow the freshest readable poll (None when the
    engine stops reporting a field - never a stale zero); temp_c keeps
    its last real reading so the latch never loses its basis."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_state("a")
    await _poll_with(g, st, (200, {"hardware": {"gpu_temp": 95.0, "cpu": 10.0}}))
    assert st.temp_c == 95.0 and st.cpu_pct == 10.0
    await _poll_with(g, st, (200, {"hardware": {"gpu_temp": None}}))
    assert st.temp_c == 95.0, "temp keeps the last reading (latch stability)"
    assert st.cpu_pct is None, "facts follow the fresh snapshot"


async def test_poll_stores_pcie_link_facts():
    """0.8.13: the same poll stores the PCIe link facts on state - flat
    shape first, then an array poll replacing them with the slowest-card
    aggregation. Snapshot semantics: an unreported field clears to None."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_state("a")
    await _poll_with(g, st, (200, {"hardware": {
        "gpu_pcie_gen_max": 4, "gpu_pcie_width": 16,
        "gpu_pcie_rx_mb": 100.0, "gpu_pcie_tx_mb": 40.0}}))
    assert (st.pcie_gen_max, st.pcie_width) == (4, 16)
    assert st.pcie_rx_mb == pytest.approx(100.0)
    await _poll_with(g, st, (200, {"hardware": {"gpus": [
        {"index": 0, "pcie_gen_max": 4, "pcie_width": 16},
        {"index": 1, "pcie_gen_max": 3, "pcie_width": 8}]}}))
    assert st.pcie_gen_max == 3 and st.pcie_width == 8
    assert st.pcie_rx_mb is None, "no rx reported -> snapshot clears it"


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


async def test_e2e_hardware_facts_reach_the_feeds(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.6.9: a Basalt-style per-card array engine publishes its facts on
    /_view (dashboard feed) and /_status (ops slice), and the guard keys
    on the hottest card end to end. 0.8.13: the PCIe link facts ride the
    same path - slowest card headlines, RX/TX summed."""
    box = fake_launcher(decode_tps=100)
    cfg = _make_cfg([("box", box, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        await box.lever(c, gpus=[
            {"index": 0, "temp": 66, "util": 98, "mem_used": 1 << 30,
             "mem_total": 2 << 30, "power": 100.0,
             "pcie_gen_max": 4, "pcie_width": 16,
             "pcie_rx_mb": 120.0, "pcie_tx_mb": 45.5},
            {"index": 1, "temp": 92, "util": 40, "mem_used": 1 << 30,
             "mem_total": 2 << 30, "power": 100.0,
             "pcie_gen_max": 3, "pcie_width": 8,
             "pcie_rx_mb": 30.0, "pcie_tx_mb": 12.0}],
            cpu=33.0, ram_used=8 << 30, ram_total=32 << 30)
        st = await _wait_status(c, "box", lambda e: e["temp_c"] == 92.0)
        assert st["thermal_hold"]                    # 92 >= default disable 90
        assert st["cpu_pct"] == 33.0
        assert st["vram_used"] == 2 << 30
        view = (await c.get("/_view")).json()
        b = next(x for x in view["backend_list"] if x["id"] == "box")
        assert b["temp_c"] == 92.0                   # hottest card
        assert b["cpu_pct"] == 33.0
        assert b["ram_used"] == 8 << 30 and b["ram_total"] == 32 << 30
        assert b["vram_used"] == 2 << 30 and b["vram_total"] == 4 << 30
        assert b["power_w"] == 200.0
        assert b["gpu_util"] == pytest.approx(69.0)
        assert b["gpu_count"] is None                # fake emits no hardware_static
        assert [g["temp_c"] for g in b["gpus"]] == [66.0, 92.0]
        assert b["pcie_gen_max"] == 3                # slowest link headlines
        assert b["pcie_width"] == 8
        assert b["pcie_rx_mb"] == pytest.approx(150.0)
        assert [g["pcie_width"] for g in b["gpus"]] == [16, 8]
        assert st["pcie_gen_max"] == 3               # the ops slice too


async def test_e2e_served_dashboard_pins_the_held_chip(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.6.10: a held box must not masquerade as Ready. The chip flip is
    client-side, so pin the shipped artifact: the HTML served at / carries
    the Held branch keyed on thermal_hold, and the status feed the chip
    reads is the one the e2e tests above assert on."""
    box = fake_launcher()
    cfg = _make_cfg([("hot", box, 100)])
    base, _ = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.get("/")
        assert r.status_code == 200
        assert "thermal_hold" in r.text           # the feed the chip reads
        assert 'c-amber">Held' in r.text          # the badge branch itself

async def test_poll_flat_shape_reading():
    """Flat-scalar /metrics body (Strata 0.1.x shape): temperature still
    parsed. No family side effect - 0.7.1 removed the metrics fingerprint
    (it misfired on Basalt's live block and missed 0.1.79's slots-less
    live block); engine identity is the /health service string."""
    g = ThermalGuard({}, interval=20.0)
    st = mk_guarded()
    await _poll_with(g, st, (200, {"gpu_temp": 46}))
    assert st.temp_c == 46.0
    assert not st.thermal_hold
