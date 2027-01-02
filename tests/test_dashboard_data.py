"""0.6.0 dashboard data layer: observation ring, KPI window, sparklines,
event log, admin test-connection. Presentation data only - none of it may
feed routing, and none of it may carry secrets on the public endpoint."""
import asyncio
import json
import time

import pytest

from test_server import (ADMIN_PW, API_KEY, MODEL, H, _client, auth,
                         chat_body, make_config)

from wp.backends import InFlightHandle
from wp.events import EventLog

from conftest import mk_job, mk_router, mk_state


# ---------- EventLog unit ----------

def test_eventlog_ring_and_order():
    el = EventLog(cap=3)
    for i in range(5):
        el.add("config", f"e{i}")
    assert len(el) == 3                      # oldest dropped at capacity
    rec = el.recent()
    assert [e["text"] for e in rec] == ["e4", "e3", "e2"]   # newest first
    assert rec[0]["kind"] == "config" and rec[0]["backend"] is None


def test_eventlog_state_event_shape():
    el = EventLog()
    el.add("state", "online_idle → online_loaded", backend="gpu-1",
           frm="online_idle", to="online_loaded")
    e = el.recent()[0]
    assert e["from"] == "online_idle" and e["to"] == "online_loaded"
    assert e["backend"] == "gpu-1"


# ---------- Router observation ring (unit) ----------

def _dispatched_job(router, bid: str, rid: str = "r1",
                    dispatch_ago: float = 0.0, waited: float = 0.0):
    """A job mid-flight on `bid`: dispatched dispatch_ago seconds ago,
    having waited `waited` seconds in the queue before that."""
    job = mk_job(rid)
    handle = InFlightHandle(rid=rid, dispatched_at=time.time() - dispatch_ago,
                            eta_total_s=10.0)
    router.states[bid].active.append(handle)
    job.handle = handle
    job.backend_id = bid
    if waited:
        job.queued_at = handle.dispatched_at - waited
    return job


async def test_finish_done_records_observation(tmp_path):
    r = mk_router({"a": mk_state("a")}, tmp_path)
    job = _dispatched_job(r, "a", dispatch_ago=1.5, waited=2.0)
    job.handle.obs = {"tokens_out": 100, "decode_s": 2.0, "cached_tokens": 40}
    await r.finish(job, outcome="done")
    assert len(r.observations) == 1
    o = r.observations[-1]
    assert o["kind"] == "done" and o["backend"] == "a" and o["rid"] == "r1"
    assert o["tokens_out"] == 100 and o["cached_tokens"] == 40
    assert o["decode_s"] == 2.0
    assert o["eta_s"] == 10.0
    assert 1.9 < o["waited_s"] < 2.3          # dispatch - queued_at
    assert 1.4 < o["actual_s"] < 2.0          # finish - dispatch


async def test_finish_outcome_kinds(tmp_path):
    r = mk_router({"a": mk_state("a")}, tmp_path)

    # pre-output failover: finish(None) with NO first token -> skipped
    job = _dispatched_job(r, "a", rid="requeue")
    await r.finish(job)
    assert len(r.observations) == 0

    # died after output started: finish(None) WITH first token -> error
    job = _dispatched_job(r, "a", rid="spoke")
    job.handle.first_token_at = time.time()
    await r.finish(job)
    assert r.observations[-1]["kind"] == "error"
    assert r.observations[-1]["ttft_s"] is not None

    # explicit stream outcomes
    job = _dispatched_job(r, "a", rid="upstream")
    await r.finish(job, outcome="upstream_error")
    assert r.observations[-1]["kind"] == "error"
    job = _dispatched_job(r, "a", rid="walked")
    await r.finish(job, outcome="cancelled")
    assert r.observations[-1]["kind"] == "cancelled"
    assert len(r.observations) == 3


async def test_stamp_cancelled_records_observation(tmp_path):
    r = mk_router({"a": mk_state("a")}, tmp_path)
    job = _dispatched_job(r, "a", rid="dc")
    await r.stamp_cancelled(job)
    assert len(r.observations) == 1
    assert r.observations[-1]["kind"] == "cancelled"


def test_record_outcome_error_exhausted(tmp_path):
    r = mk_router({"a": mk_state("a")}, tmp_path)
    r.record_outcome_error("rX", MODEL, "a")
    o = r.observations[-1]
    assert o["kind"] == "error" and o["backend"] == "a" and o["rid"] == "rX"
    assert o["actual_s"] is None              # attempt timing unknown there


def _obs(kind, **kw):
    base = {"ts": time.time(), "rid": "x", "model": MODEL, "backend": "a",
            "kind": kind, "actual_s": None, "ttft_s": None, "eta_s": None,
            "waited_s": 0.0, "tokens_out": None, "decode_s": None,
            "cached_tokens": None}
    base.update(kw)
    return base


def test_kpi_window_math(tmp_path):
    r = mk_router({"a": mk_state("a")}, tmp_path)
    now = time.time()
    # 4 done: durations 1,2,3,4 -> p50 2.5, p95 3.85 (interpolated)
    for i, dur in enumerate((1.0, 2.0, 3.0, 4.0)):
        r.observations.append(_obs(
            "done", ts=now - 10 - i, actual_s=dur, eta_s=dur / 2,
            tokens_out=100, decode_s=2.0, cached_tokens=(40 if i == 0 else 0)))
    # cache: 1 of 4 reporters hit -> 25%
    r.observations.append(_obs("error", ts=now - 5))
    r.observations.append(_obs("error", ts=now - 4))
    r.observations.append(_obs("cancelled", ts=now - 3, waited_s=7.0))
    r.observations.append(_obs("done", ts=now - 400, actual_s=99.0))  # out
    k = r.kpi_window(300.0)
    assert k["requests"] == 7                 # 4 done + 2 error + 1 cancelled
    assert k["requests_per_min"] == pytest.approx(7 * 60 / 300, abs=0.2)
    assert k["p50_s"] == pytest.approx(2.5)
    assert k["p95_s"] == pytest.approx(3.85)
    assert k["tokens_per_s"] == pytest.approx(50.0)   # 400 toks / 8 decode-s
    assert k["eta_ratio"] == pytest.approx(2.0)        # actual = 2x eta each
    assert k["cache_hit_pct"] == 25
    assert k["errors"] == 2 and k["error_pct"] == pytest.approx(29, abs=1)
    assert k["cancelled"] == 1
    # waits: 0x6 (done+errors) + 7 (cancelled) -> mean 1.0, max 7.0
    assert k["queue"]["avg_wait_s"] == pytest.approx(1.0)
    assert k["queue"]["max_wait_s"] == 7.0
    assert k["queue"]["waiting"] == 0


def test_kpi_window_empty(tmp_path):
    r = mk_router({"a": mk_state("a")}, tmp_path)
    k = r.kpi_window(300.0)
    assert k["requests"] == 0
    assert k["p50_s"] is None and k["p95_s"] is None
    assert k["tokens_per_s"] is None and k["eta_ratio"] is None
    assert k["cache_hit_pct"] is None and k["error_pct"] is None
    assert k["queue"]["avg_wait_s"] is None


def test_decode_sparks_bucketing(tmp_path):
    r = mk_router({"a": mk_state("a"), "b": mk_state("b")}, tmp_path)
    now = time.time()
    # two samples for "a" in the same 60s bucket (3600/60): 50 and 30 -> 40.
    # Offsets stay well inside one bucket (58.5 and 58.3 of 60) so no
    # clock epsilon between test and server can straddle a boundary.
    r.observations.append(_obs("done", ts=now - 90, tokens_out=100, decode_s=2.0))
    r.observations.append(_obs("done", ts=now - 100, tokens_out=60, decode_s=2.0))
    # one for "b" in its own recent bucket
    r.observations.append(_obs("done", backend="b", ts=now - 10,
                               tokens_out=50, decode_s=1.0))
    # excluded: too old, no tokens, no decode window
    r.observations.append(_obs("done", ts=now - 7200, tokens_out=10, decode_s=1.0))
    r.observations.append(_obs("done", ts=now - 20))                    # no tokens
    r.observations.append(_obs("done", ts=now - 20, tokens_out=10))     # no decode_s
    sparks = r.decode_sparks(3600.0, 60)
    assert "b" in sparks and len(sparks["b"]) == 1
    assert sparks["b"][0][1] == pytest.approx(50.0)
    assert "a" in sparks and len(sparks["a"]) == 1
    assert sparks["a"][0][1] == pytest.approx(40.0)   # bucket mean of 50 and 30
    # every point is [timestamp, rate] with the timestamp inside the window
    for ts, rate in sparks["a"]:
        assert now - 3600 <= ts <= now and rate > 0


# ---------- end-to-end: public view, traffic, admin events ----------

async def test_view_carries_window_data_and_no_secrets(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        # one real request through the router
        r = await c.post("/v1/chat/completions", json=chat_body(),
                         headers=auth())
        assert r.status_code == 200, r.text
        raw = (await c.get("/_view")).text
        v = json.loads(raw)
        assert "kpis" in v and "sparks" in v and "events" in v
        assert v["kpis"]["requests"] >= 1
        assert v["kpis"]["p50_s"] is not None
        assert len(v["decisions"]) >= 1
        # learned stats gained the per-metric evidence counts
        st = v["stats"]["a"]
        assert st["n_samples"] >= 1
        for key in ("n_decode_obs", "n_prefill_obs", "n_cold_obs"):
            assert key in st
        # public payload stays secret-free
        assert API_KEY not in raw
        assert cfg.settings.admin_password_hash not in raw
        # the prober has been probing: a state transition landed in events
        for _ in range(50):
            if (await c.get("/_view")).json()["events"]:
                break
            await asyncio.sleep(0.1)
        ev = (await c.get("/_view")).json()["events"][0]
        assert ev["kind"] == "state" and ev["backend"] == "a"
        assert ev["from"] and ev["to"]
        # the observation ring is admin-only now: the signed-in slice
        # carries it, the public feed does not
        assert "observations" not in v
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        sl = (await c.get("/admin/api/dashboard")).json()
        assert len(sl["observations"]) >= 1
        assert sl["observations"][-1]["kind"] == "done"


async def test_admin_config_events_name_fields_not_values(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}
        # add a backend carrying an api_key: the event must name the id
        # only, NEVER the key value
        r = await c.post("/admin/api/backends", json={
            "id": "tmp1", "name": "tmp1",
            "base_url": "http://127.0.0.1:9/v1", "models": [MODEL],
            "api_key": "sk-secret-should-not-leak"}, headers=hdrs)
        assert r.status_code == 200
        r = await c.patch("/admin/api/backends/tmp1",
                          json={"slots": 2, "api_key": "sk-secret-2"},
                          headers=hdrs)
        assert r.status_code == 200
        r = await c.patch("/admin/api/settings",
                          json={"default_model": MODEL}, headers=hdrs)
        assert r.status_code == 200
        r = await c.delete("/admin/api/backends/tmp1", headers=hdrs)
        assert r.status_code == 200
        events = (await c.get("/admin/api/dashboard",
                              headers=hdrs)).json()["events"]
        texts = " | ".join(e["text"] for e in events)
        assert "backend added: tmp1" in texts
        assert "backend edited: tmp1" in texts and "slots" in texts
        assert "settings changed" in texts and "default_model" in texts
        assert "backend deleted: tmp1" in texts
        assert "sk-secret" not in texts
        raw = (await c.get("/_view")).text
        assert "sk-secret-should-not-leak" not in raw
        assert "sk-secret-2" not in raw


async def test_test_connection_endpoint(fake_launcher, waypoint_launcher,
                                        tmp_path):
    a = fake_launcher()
    # locked mode: the 401/403 assertions below ARE the login_required=true
    # policy. Open mode (the default) accepts anonymous calls - covered by
    # test_admin_open_mode_allows_anonymous_edits (test_server.py) and the
    # anonymous-slice check in test_public_feed_gates_admin_only_fields.
    cfg = make_config([H("a", a, 100)], login_required=True)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        # auth required
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": a.base_url + "/v1"})
        assert r.status_code == 401
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}
        # CSRF required on POST
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": a.base_url + "/v1"})
        assert r.status_code == 403
        # reachable fake engine: /health answers
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": a.base_url + "/v1"}, headers=hdrs)
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True and body["status_code"] == 200
        assert body["latency_ms"] >= 0
        # open engine: the key check runs, passes unauthenticated, no alarm
        auth = body["auth"]
        assert auth["checked"] is True and auth["ok"] is True
        assert auth["key_sent"] is False and auth["status_code"] == 200
        # unreachable port: clean ok=false, not a 500
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": "http://127.0.0.1:1/v1"},
                         headers=hdrs)
        assert r.status_code == 200 and r.json()["ok"] is False
        # non-HTTP scheme: 400 before any socket work
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": "ftp://example.test"},
                         headers=hdrs)
        assert r.status_code == 400
        # missing base_url: 400
        r = await c.post("/admin/api/test-connection", json={}, headers=hdrs)
        assert r.status_code == 400
        # the probe changed NO routing state
        v = (await c.get("/_view")).json()
        assert v["backend_list"][0]["id"] == "a"


async def test_test_connection_flags_a_rejected_api_key(
        fake_launcher, waypoint_launcher, tmp_path, monkeypatch):
    """0.6.12: /health stays open on keyed engines (the live fleet's exact
    behavior - the fake reproduces it), so reachability alone reported a box
    with a wrong key as fine while every routed request got a 401. The test
    must probe the engine's model list with the configured key and flag
    rejection instead of going green."""
    a = fake_launcher(api_key="right-key")
    base_url = a.base_url + "/v1"
    cfg = make_config([H("a", a, 100)], login_required=True)
    cfg.backends[0].api_key = "right-key"     # stored-key fallback target
    base, _ = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}

        async def test(**extra):
            r = await c.post("/admin/api/test-connection",
                             json={"base_url": base_url, **extra}, headers=hdrs)
            assert r.status_code == 200
            return r.json()

        # no key anywhere: reachable, but the engine rejects the metadata
        # call -> flagged, not green
        body = await test()
        assert body["ok"] is True and body["status_code"] == 200
        assert body["auth"]["checked"] is True
        assert body["auth"]["ok"] is False
        assert body["auth"]["key_sent"] is False
        assert body["auth"]["status_code"] == 401

        # wrong key typed into the dialog: rejected the same way
        body = await test(api_key="wrong-key")
        assert body["auth"]["ok"] is False
        assert body["auth"]["key_sent"] is True
        assert body["auth"]["status_code"] == 401

        # correct key typed in: accepted
        typed_ok = await test(api_key="right-key")
        assert typed_ok["auth"]["ok"] is True
        assert typed_ok["auth"]["status_code"] == 200

        # blank key + backend_id: the stored key is resolved server-side
        body = await test(backend_id="a")
        assert body["auth"]["ok"] is True and body["auth"]["key_sent"] is True

        # stored key via env var: resolved through os.environ
        cfg.backends[0].api_key = ""
        cfg.backends[0].api_key_env = "WP_KEY_UNDER_TEST"
        monkeypatch.setenv("WP_KEY_UNDER_TEST", "right-key")
        body = await test(backend_id="a")
        assert body["auth"]["ok"] is True and body["auth"]["key_sent"] is True

        # a typed key wins over a (wrong) stored one
        cfg.backends[0].api_key = "wrong-stored"
        body = await test(backend_id="a", api_key="right-key")
        assert body["auth"]["ok"] is True

        # the key itself never appears in any response
        for probe in (typed_ok, body):
            assert "right-key" not in json.dumps(probe)

        # unreachable: no auth claim is made
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": "http://127.0.0.1:1/v1"},
                         headers=hdrs)
        body = r.json()
        assert body["ok"] is False
        assert body["auth"]["checked"] is False
        assert body["auth"]["ok"] is None

        # no routing state changed
        v = (await c.get("/_view")).json()
        assert v["backend_list"][0]["id"] == "a"


async def test_served_dashboard_pins_the_key_check(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.6.12: the rejected-key rendering is client-side, so pin the shipped
    artifact: the HTML served at / carries the amber rejected-key branch."""
    box = fake_launcher()
    cfg = make_config([H("a", box, 100)])
    base, _ = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.get("/")
        assert r.status_code == 200
        assert "API key rejected" in r.text


async def test_admin_slice_and_test_connection_reject_logged_out(
        fake_launcher, waypoint_launcher, tmp_path):
    """Locked mode (login_required=true): the 0.6.0 admin surfaces (the
    dashboard slice, test-connection) sit behind the same gate as every
    other /admin/api route: no session -> 401. A cross-site request never
    carries the SameSite=lax session cookie, so it lands in the same 401;
    a forged same-site mutation without the CSRF header gets the 403."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], login_required=True)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        # logged out: both admin-only surfaces refuse
        r = await c.get("/admin/api/dashboard")
        assert r.status_code == 401
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": a.base_url + "/v1"})
        assert r.status_code == 401
        # signed in: the slice answers and carries what the public feed
        # must not; the public feed still refuses URLs
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        assert r.status_code == 200
        sl = (await c.get("/admin/api/dashboard")).json()
        assert sl["backend_list"][0]["base_url"].startswith("http://")
        assert "observations" in sl and "events" in sl
        pub = (await c.get("/_view")).json()
        pub_raw = json.dumps(pub["backend_list"])
        assert "base_url" not in pub_raw and "health_url" not in pub_raw
        # session but no CSRF header: forged mutation refused
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": a.base_url + "/v1"})
        assert r.status_code == 403


async def test_public_feed_gates_admin_only_fields(
        fake_launcher, waypoint_launcher, tmp_path):
    """/_view is the logged-out feed: state events only (sleep/wake,
    offline/online, enabled/disabled), no backend URLs, no per-request
    observation ring - in BOTH login policies. Config/stats events and URLs
    live in the slice at /admin/api/dashboard, which follows the same
    policy as the rest of /admin/api: open mode (the default here) serves
    it anonymously, locked mode demands a session (the reject test covers
    that half)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])          # default: open mode
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        # open mode: the slice is public - URLs ride it even though /_view
        # refuses them
        sl0 = (await c.get("/admin/api/dashboard")).json()
        assert sl0["backend_list"][0]["base_url"].startswith("http://")
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}
        r = await c.patch("/admin/api/settings",
                          json={"default_model": MODEL}, headers=hdrs)
        assert r.status_code == 200
        pub = None
        for _ in range(50):
            pub = (await c.get("/_view")).json()
            if any(e["kind"] == "state" for e in pub["events"]):
                break
            await asyncio.sleep(0.1)
        kinds = {e["kind"] for e in pub["events"]}
        assert kinds and kinds <= {"state"}
        pub_raw = json.dumps(pub["backend_list"])
        assert "base_url" not in pub_raw and "health_url" not in pub_raw
        assert "observations" not in pub
        # the signed-in slice keeps the config event and the URLs
        sl = (await c.get("/admin/api/dashboard")).json()
        assert "config" in {e["kind"] for e in sl["events"]}
        assert sl["backend_list"][0]["base_url"]


# ---------- family badge resolution (0.7.0) ----------

def test_backend_dict_family_pin_wins_over_fingerprint():
    """The family badge resolves server-side: the manual engine pin beats
    the stored fingerprint; unknown ids pass through as their own label."""
    from wp.config import Backend
    from wp.server import _backend_dict
    st = mk_state("a")
    st.detected = {"family": "strata"}
    b = Backend(id="a", name="A", base_url="http://192.0.2.10/v1",
                engine="basalt")
    d = _backend_dict(b, public=False, st=st)
    assert d["family"] == "basalt"                  # pin wins
    assert d["family_label"] == "Basalt"            # registry label
    b2 = Backend(id="a", name="A", base_url="http://192.0.2.10/v1")
    d2 = _backend_dict(b2, public=False, st=st)
    assert d2["family"] == "strata"
    assert d2["family_label"] == "Strata"
    # unknown family id: the raw string is its own label
    b3 = Backend(id="a", name="A", base_url="http://192.0.2.10/v1",
                 engine="weird-engine")
    d3 = _backend_dict(b3, public=False, st=None)
    assert d3["family"] == "weird-engine"
    assert d3["family_label"] == "weird-engine"
    # no pin, no state: no family
    d4 = _backend_dict(b2, public=False, st=None)
    assert d4["family"] == ""


def test_backend_dict_asleep_flag():
    """0.8.17: the parked flag rides the feed door, age-gated like the
    rest of the occupancy picture: a fresh "asleep" reading with polling
    on = True; stale, polling off or any other state = False (the chip
    degrades to today's Ready)."""
    from wp.config import Backend
    from wp.server import _backend_dict
    b = Backend(id="a", name="A", base_url="http://192.0.2.10/v1")
    st = mk_state("a")
    st.occ_state = "asleep"
    st.occ_seen = time.time()
    assert _backend_dict(b, public=False, st=st,
                         occ_interval=2.0)["asleep_now"] is True
    st.occ_seen = time.time() - 30.0            # stale
    assert _backend_dict(b, public=False, st=st,
                         occ_interval=2.0)["asleep_now"] is False
    st.occ_seen = time.time()
    assert _backend_dict(b, public=False, st=st,
                         occ_interval=0.0)["asleep_now"] is False   # off
    st.occ_state = "idle"
    assert _backend_dict(b, public=False, st=st,
                         occ_interval=2.0)["asleep_now"] is False


def test_backend_dict_family_service_beats_stored_fingerprint():
    """0.7.1: the engine's self-reported /health service (captured by the
    prober into st.observed) outranks the stored shape fingerprint -
    derivatives serve the parent's /props shape, so only the service
    string can name them. The pin still wins over everything."""
    from wp.config import Backend
    from wp.server import _backend_dict
    st = mk_state("a")
    st.detected = {"family": "llamacpp"}          # props-shape fallback
    st.observed["service"] = "strata"             # first-party identity
    b = Backend(id="a", name="A", base_url="http://192.0.2.10/v1")
    d = _backend_dict(b, public=False, st=st)
    assert d["family"] == "strata"
    # unknown service string: no identity claim, stored fingerprint stands
    st.observed["service"] = "fake"
    d2 = _backend_dict(b, public=False, st=st)
    assert d2["family"] == "llamacpp"
    # pin beats the service string too
    b2 = Backend(id="a", name="A", base_url="http://192.0.2.10/v1",
                 engine="basalt")
    d3 = _backend_dict(b2, public=False, st=st)
    assert d3["family"] == "basalt"


def test_backend_dict_carries_pcie_link_facts():
    """0.8.13: the PCIe link facts ride the feed door like the other
    hardware scalars - present on both the public and admin dicts."""
    from wp.config import Backend
    from wp.server import _backend_dict
    st = mk_state("a")
    st.pcie_gen_max = 3
    st.pcie_width = 8
    st.pcie_rx_mb = 12.5
    st.pcie_tx_mb = 4.0
    b = Backend(id="a", name="A", base_url="http://192.0.2.10/v1")
    for public in (True, False):
        d = _backend_dict(b, public=public, st=st)
        assert d["pcie_gen_max"] == 3 and d["pcie_width"] == 8
        assert d["pcie_rx_mb"] == pytest.approx(12.5)
        assert d["pcie_tx_mb"] == pytest.approx(4.0)
