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
        # the routing table joins decisions with terminal observations
        assert len(v["observations"]) >= 1
        assert v["observations"][-1]["kind"] == "done"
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
        events = (await c.get("/_view")).json()["events"]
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
    cfg = make_config([H("a", a, 100)])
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