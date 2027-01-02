"""Full-stack server tests (wp/server.py): auth, OpenAI-compatible API,
streaming with real client disconnect, admin API + CSRF + redaction.

Everything runs for real: Waypoint app in a uvicorn thread, fake engines in
other uvicorn threads, plain HTTP in between.
"""
import asyncio
import json
import time

import pytest

from wp.backends import InFlightHandle
from wp.config import Backend, Config, Settings
from wp.server import App, hash_password, verify_password

MODEL = "fake-model"
API_KEY = "test-key-123456"
ADMIN_PW = "open-sesame-42"


def make_config(handles, **settings_kw):
    s = Settings(api_keys=[API_KEY], default_model=MODEL, probe_interval_s=0.3,
                 probe_timeout_s=0.9, admin_password_hash=hash_password(ADMIN_PW))
    for k, v in settings_kw.items():
        setattr(s, k, v)
    backends = [
        Backend(id=h.bid, name=h.bid, base_url=h.handle.base_url + "/v1",
                models=[MODEL], slots=1,
                seed_decode_tps=h.decode_tps, seed_prefill_tps=2000)
        for h in handles
    ]
    return Config(settings=s, backends=backends)


class H:
    def __init__(self, bid, handle, decode_tps):
        self.bid, self.handle, self.decode_tps = bid, handle, decode_tps


def chat_body(**kw):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": "say hi please"}],
            "max_tokens": 32}
    body.update(kw)
    return body


def auth():
    return {"Authorization": f"Bearer {API_KEY}"}


# ---------- units ----------

def test_password_hash_roundtrip():
    h = hash_password("abc123")
    assert verify_password("abc123", h)
    assert not verify_password("wrong", h)
    assert not verify_password("abc123", "garbage")
    assert "abc123" not in h          # no plaintext leakage


# ---------- /_status and /v1 auth ----------

async def test_status_open_and_secret_free(fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.get(base + "/_status")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert "a" in data["backends"]
    # dashboard fleet-card fields: capacity, learned speed, idle age
    bid = data["backends"]["a"]
    assert bid["slots"] == 1
    assert "decode_tps" in bid and "last_busy_s" in bid
    assert bid["last_busy_s"] is None          # nothing served yet
    assert API_KEY not in r.text


async def test_status_and_models_reflect_engine_reported_facts(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.3.5: engine-reported facts fill the AUTO fields (reported model,
    vision, idle-unload window, context); a MANUAL config value always
    wins over detection."""
    a = fake_launcher(images=True, idle_unload=1500.0)
    cfg = make_config([H("a", a, 100)])
    cfg.backends[0].set_manual("max_context", 4096)   # manual pin
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        # wait for the prober's first health ingest (fast cadence in tests)
        st = {}
        for _ in range(50):
            st = (await c.get("/_status")).json()
            if st["backends"]["a"].get("model"):
                break
            await asyncio.sleep(0.1)
        assert st["backends"]["a"]["model"] == MODEL
        assert st["backends"]["a"]["idle_unload_s"] == 1500.0  # auto: detected
        r = await c.get("/v1/models", headers=auth())
        meta = next(m for m in r.json()["data"] if m["id"] == MODEL)["meta"]
        assert meta["reported_model"] == MODEL
        assert meta["vision"] is True        # auto: engine reports images
        assert meta["max_context"] == 4096   # manual beats detected 131072
        assert meta["idle_unload_s"] == 1500.0


def _client(base):
    import httpx
    return httpx.AsyncClient(trust_env=False, timeout=15, base_url=base)


async def _raw_chat_socket(base, body):
    """One chat request over a raw socket: send it, hand back the connection
    so the test can close it WITHOUT ever reading a response - a client that
    vanishes mid-request. uvicorn's cycle then reports http.disconnect to
    everything watching receive() (the v1_chat disconnect watcher,
    StreamingResponse's own listener)."""
    import urllib.parse
    u = urllib.parse.urlparse(base)
    reader, writer = await asyncio.open_connection(u.hostname, u.port)
    payload = json.dumps(body).encode()
    head = (f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {u.netloc}\r\n"
            f"Authorization: Bearer {API_KEY}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n").encode()
    writer.write(head + payload)
    await writer.drain()
    return reader, writer


async def _wait_until(cond, timeout, interval=0.05):
    """Poll cond() until true; False if it never became true in time."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        await asyncio.sleep(interval)
    return cond()


async def test_serves_exposes_client_names_and_status_shows_decisions(
        fake_launcher, waypoint_launcher, tmp_path):
    """A backend with `serves` advertises client-facing names in /v1/models,
    routes them by wire id, and /_status exposes recent routing decisions."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg.backends[0].serves = {"unified": MODEL}      # client "unified" -> wire MODEL
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.get("/v1/models", headers=auth())
        ids = [m["id"] for m in r.json()["data"]]
        assert "unified" in ids and MODEL not in ids
        r = await c.post("/v1/chat/completions",
                         json=chat_body(model="unified"), headers=auth())
        assert r.status_code == 200
        st = (await c.get("/_status")).json()
        assert st["decisions"], "expected routing decisions in /_status"
        d = st["decisions"][-1]
        assert d["backend"] == "a"
        # the finished request stamped its real duration + numeric breakdown
        assert d["actual_s"] is not None and d["actual_s"] > 0
        assert d["parts"]["decode_s"] > 0
        # and the backend now reports an idle age (engine timer restarted)
        b = st["backends"]["a"]
        assert b["last_busy_s"] is not None
        assert API_KEY not in r.text


async def test_models_and_chat_require_key(fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        assert (await c.get("/v1/models")).status_code == 401
        assert (await c.get("/v1/models", headers={"Authorization": "Bearer wrong"}
                            )).status_code == 401
        r = await c.get("/v1/models", headers=auth())
        assert r.status_code == 200
        ids = [m["id"] for m in r.json()["data"]]
        assert MODEL in ids and {"auto", "fast", "best"} <= set(ids)
        meta = next(m for m in r.json()["data"] if m["id"] == MODEL)["meta"]
        assert meta["backends"] == ["a"]

        assert (await c.post("/v1/chat/completions", json=chat_body())).status_code == 401
        r = await c.post("/v1/chat/completions", json=chat_body(), headers=auth())
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "a"
        assert r.json()["choices"][0]["finish_reason"] == "stop"
        # invalid JSON body
        r = await c.post("/v1/chat/completions", content=b"{not json",
                         headers={**auth(), "Content-Type": "application/json"})
        assert r.status_code == 400


async def test_bare_path_compat_routes_enforce_same_auth(fake_launcher,
                                                         waypoint_launcher,
                                                         tmp_path):
    """0.4.1: clients that configure the baseURL WITHOUT the /v1 suffix hit
    /models and /chat/completions directly. The old app answered Starlette's
    default 404 - the client-side "The model couldn't respond" - on every
    request. The bare paths are the same handlers: identical auth, identical
    semantics."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        assert (await c.get("/models")).status_code == 401
        assert (await c.get("/models",
                            headers={"Authorization": "Bearer wrong"}
                            )).status_code == 401
        assert (await c.post("/chat/completions",
                             json=chat_body())).status_code == 401
        r = await c.get("/models", headers=auth())
        assert r.status_code == 200
        assert MODEL in [m["id"] for m in r.json()["data"]]
        r = await c.post("/chat/completions", json=chat_body(), headers=auth())
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "a"
        assert r.json()["choices"][0]["finish_reason"] == "stop"


async def test_stream_via_server(fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher(decode_tps=200)
    cfg = make_config([H("a", a, 200)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        async with c.stream("POST", "/v1/chat/completions",
                            json=chat_body(stream=True), headers=auth()) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            assert r.headers["x-waypoint-backend"] == "a"
            chunks = []
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    chunks.append(line)
            assert len(chunks) > 5
            last = json.loads(chunks[-1][len("data: "):])
            assert last["choices"][0]["finish_reason"] == "stop"


async def test_client_disconnect_midstream_frees_everything(fake_launcher,
                                                            waypoint_launcher,
                                                            tmp_path):
    """Kill the client mid-stream: upstream generation must stop and both the
    Waypoint slot and engine slot must be freed."""
    a = fake_launcher(decode_tps=10)          # 32 tokens at 10 tok/s = 3.2 s
    cfg = make_config([H("a", a, 10)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        async with c.stream("POST", "/v1/chat/completions",
                            json=chat_body(stream=True, max_tokens=64),
                            headers=auth()) as r:
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    break                      # got the first token; leave
        # context exit closes the connection
    deadline = time.time() + 6
    while time.time() < deadline:
        if (len(a.engine.inflight) == 0
                and len(appobj.states["a"].active) == 0
                and len(appobj.router.waiting) == 0):
            break
        await asyncio.sleep(0.05)
    assert len(a.engine.inflight) == 0, "engine kept generating after disconnect"
    assert len(appobj.states["a"].active) == 0, "Waypoint slot leaked"
    assert a.engine.requests_served >= 1      # partial request accounted


async def test_client_disconnect_while_queued_never_dispatches_zombie_work(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.5.2 kill test A: a client that vanishes WHILE QUEUED must
    not have its job dispatched later. That was zombie work - nothing in
    the request path watched the client connection, so the vanished
    client's job dispatched when the slot freed and generated a full
    answer for a dead client. The disconnect watcher now cancels the
    queued chat() the moment the peer is gone; the router tears the job
    down; the backend never sees the request at all."""
    a = fake_launcher(decode_tps=10)          # 32 tokens @ 10 tok/s = 3.2 s
    cfg = make_config([H("a", a, 10)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        # occupy the only slot with a slow generation (fire-and-forget)
        t1 = asyncio.create_task(c.post("/v1/chat/completions",
                                        json=chat_body(), headers=auth()))
        try:
            assert await _wait_until(
                lambda: (len(appobj.states["a"].active) == 1
                         and len(a.engine.inflight) == 1), 5), \
                "request 1 never reached the backend"
            # a second client arrives: no slot free, so it QUEUES
            _reader, writer = await _raw_chat_socket(base, chat_body())
            assert await _wait_until(
                lambda: len(appobj.router.waiting) == 1, 5), \
                "request 2 never queued"
            # ... and vanishes while waiting. The watcher must tear the
            # queued job down PROMPTLY - long before request 1 finishes
            # (3.2 s), the only moment an undispatched zombie could start.
            writer.close()
            assert await _wait_until(
                lambda: len(appobj.router.waiting) == 0, 1.5), \
                "queued job of a vanished client was not torn down"
            # the slot holder completes normally
            r1 = await asyncio.wait_for(t1, 8)
            assert r1.status_code == 200
            # THE POINT: the backend never started the vanished client's job
            assert a.engine.requests_started == 1, \
                "zombie work: backend generated for a client that was gone"
            assert a.engine.requests_served == 1
            assert len(appobj.states["a"].active) == 0, "Waypoint slot leaked"
            assert len(appobj.router.waiting) == 0
            assert len(a.engine.inflight) == 0, "engine kept generating"
        finally:
            if not t1.done():
                t1.cancel()


async def test_client_disconnect_during_prefill_stops_generation_and_frees_slot(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.5.2 kill test B: kill a STREAMING client during prefill -
    before any token reaches the client, so the request is still inside
    chat() (watcher territory, not the StreamingResponse phase). The
    watcher must cancel the in-flight chat, close the upstream response
    (the engine sees the TCP close and STOPS generating mid-prefill) and
    free the Waypoint slot - all long before the ~3 s prefill ends."""
    a = fake_launcher(decode_tps=10)
    cfg = make_config([H("a", a, 10)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    # 24k chars ~ 6000 tokens ~ 3 s prefill at the 2000 tok/s seed rate;
    # the TTFT watchdog (predicted prefill + >=30% grace) stays far away
    big = chat_body(stream=True,
                    messages=[{"role": "user", "content": "x" * 24000}])
    async with _client(base) as c:
        _reader, writer = await _raw_chat_socket(base, big)
        assert await _wait_until(lambda: len(a.engine.inflight) == 1, 5), \
            "generation never started"
        # the client vanishes while the gateway still waits for the first
        # token: nothing has been emitted, the watcher owns this request
        writer.close()
        assert await _wait_until(
            lambda: (len(a.engine.inflight) == 0
                     and len(appobj.states["a"].active) == 0
                     and a.engine.requests_served == 1), 1.5), \
            "disconnect during prefill did not stop generation / free slot"
        # the dispatch-time decision row is stamped cancelled, not left
        # "~running" forever on the dashboard
        st = (await c.get("/_status")).json()
        outcomes = [d.get("outcome") for d in st["decisions"]
                    if d.get("backend") == "a"]
        assert "cancelled" in outcomes, outcomes


async def test_queue_shed_is_a_retryable_429_not_a_terminal_502(
        fake_launcher, waypoint_launcher, tmp_path, caplog):
    """0.5.1 acceptance, wire level: every drop in the 2026-12-23 heavy
    runs was a TERMINAL 502 after ~120 s of queue waiting. A waiter that
    crosses the adaptive deadline is now shed RETRYABLY: 429 + Retry-After
    (OpenAI rate_limit_error) with a drain-based hint, and the retry
    succeeds once a slot frees - the shed never touched a backend, so it
    consumed no attempt. The small floor here stands in for the adaptive
    deadline; the hammer client counts 429 as ok=False, which is why the
    deadline must prevent sheds under load and the 429 stays the net."""
    a = fake_launcher(decode_tps=100)
    cfg = make_config([H("a", a, 100)], queue_max_wait_s=0.3)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        # hold the only slot with a long-ETA handle: the next request queues
        appobj.states["a"].active.append(
            InFlightHandle("held", time.time(), 999.0))

        t0 = time.time()
        r = await c.post("/v1/chat/completions", json=chat_body(), headers=auth())
        elapsed = time.time() - t0

        assert r.status_code == 429
        # shed at the deadline, not the old ~120 s zombie wait
        assert elapsed < 10.0, f"shed took {elapsed:.1f}s"
        retry_after = float(r.headers["retry-after"])
        assert 5.0 <= retry_after <= 120.0
        err = r.json()["error"]
        assert err["type"] == "rate_limit_error"
        assert "queue" in err["message"]

        # 0.5.2: the shed must be visible OUTSIDE the 429 body -
        # a decision-log row, the /_status counters and a gateway log line.
        # Before 0.5.2 the decision log had NO shed rows: saturation was
        # invisible after the fact.
        st = (await c.get("/_status")).json()
        shed_rows = [d for d in st["decisions"] if d.get("shed")]
        assert len(shed_rows) == 1, shed_rows
        row = shed_rows[0]
        assert row["backend"] is None          # never reached a backend
        assert row["shed_kind"] == "deadline"  # the 0.3 s floor fired
        assert 5.0 <= row["retry_after_s"] <= 120.0
        assert row["waited_s"] >= 0.2
        assert st["shed"]["total"] == 1
        assert st["shed"]["by_kind"] == {"deadline": 1}
        assert st["shed"]["last_5m"] == 1
        assert st["shed"]["last_shed_ts"] is not None
        assert any("shed" in rec.getMessage() and "deadline" in rec.getMessage()
                   for rec in caplog.records), "shed never hit the gateway log"

        # retryable means retryable: once the slot frees, the same request
        # succeeds. And the served job must teach the adaptive deadline
        # (outcome="done" gate): its lifetime lands in the rolling window.
        appobj.states["a"].active.clear()
        r2 = await c.post("/v1/chat/completions", json=chat_body(), headers=auth())
        assert r2.status_code == 200
        assert r2.json()["choices"][0]["finish_reason"] == "stop"
        for _ in range(40):
            if appobj.router._lifetimes:
                break
            await asyncio.sleep(0.05)
        assert appobj.router._lifetimes, "a completed job never fed the deadline"


# ---------- dashboard ----------

async def test_dashboard_served_at_root(fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "Waypoint" in r.text
    assert API_KEY not in r.text


async def test_dashboard_html_is_no_cache(fake_launcher, waypoint_launcher,
                                          tmp_path):
    """0.5.0 workstream D: the dashboard is an operator tool - a stale
    cached copy after a deploy shows old stats/decisions and wastes
    debugging time. The HTML response must carry Cache-Control: no-cache so
    every load revalidates (same rationale as the SSE stream header)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.get("/")
    assert r.status_code == 200
    assert r.headers.get("cache-control") == "no-cache"


async def test_api_routes_keep_their_cache_semantics(fake_launcher,
                                                     waypoint_launcher,
                                                     tmp_path):
    """0.5.0 workstream D: no-cache is for the dashboard HTML ONLY. The
    JSON API routes (/_status, /_view, /v1/models) must NOT pick up the
    dashboard's cache header - their caching semantics (and auth) are
    untouched by this change."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        # /_status and /_view are public; /v1/models needs the API key -
        # the point is the cache header, not auth, so pass auth where needed
        for path, hdrs in (("/_status", {}), ("/_view", {}),
                           ("/v1/models", auth())):
            r = await c.get(path, headers=hdrs)
            assert r.status_code == 200, path
            # no cache-control inherited from the dashboard change
            assert r.headers.get("cache-control") is None, path


# ---------- admin API ----------

async def test_admin_login_and_csrf(fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    # login_required=True: this test is about the locked-mode flow (session
    # + CSRF). The default (open) mode gets its own test below.
    cfg = make_config([H("a", a, 100)], login_required=True)
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        assert (await c.post("/admin/login", json={"password": "nope"})).status_code == 401
        assert (await c.get("/admin/api/overview")).status_code == 401

        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        assert r.status_code == 200
        csrf = r.json()["csrf"]

        r = await c.get("/admin/api/overview")
        assert r.status_code == 200
        ov = r.json()
        assert "a" in ov["backends"] and ov["stats"] is not None
        assert API_KEY not in r.text, "admin overview must redact API keys"

        # write without CSRF header => refused
        new_b = {"id": "s9", "name": "Server 9", "base_url": "http://192.0.2.99:3070/v1",
                 "models": [MODEL], "slots": 1}
        r = await c.post("/admin/api/backends", json=new_b)
        assert r.status_code == 403
        r = await c.post("/admin/api/backends", json=new_b,
                         headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        # duplicate id
        r = await c.post("/admin/api/backends", json=new_b,
                         headers={"X-CSRF-Token": csrf})
        assert r.status_code == 409
        # persisted to disk
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert any(b["id"] == "s9" for b in on_disk["backends"])
        # settings patch
        r = await c.patch("/admin/api/settings", json={"best_order": ["a"]},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["best_order"] == ["a"]
        # tooltip prefs (0.8.2) ride the same settings door
        r = await c.patch("/admin/api/settings",
                          json={"tooltips_enabled": False,
                                "tooltip_duration_s": 5},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["tooltips_enabled"] is False
        assert on_disk["settings"]["tooltip_duration_s"] == 5
        # garbage is refused at the door, nothing mutated
        r = await c.patch("/admin/api/settings",
                          json={"tooltips_enabled": "yes-please"},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 400
        # delete
        r = await c.delete("/admin/api/backends/s9", headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert not any(b["id"] == "s9" for b in on_disk["backends"])
        r = await c.delete("/admin/api/backends/s9", headers={"X-CSRF-Token": csrf})
        assert r.status_code == 404

        # renaming a backend id would desync the states dict / prober /
        # in-flight jobs - must be refused
        r = await c.patch("/admin/api/backends/a", json={"id": "renamed"},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 400
        r = await c.get("/admin/api/backends")
        assert any(b["id"] == "a" for b in r.json()), "backend a must keep its id"


async def test_admin_open_mode_allows_anonymous_edits(fake_launcher,
                                                      waypoint_launcher, tmp_path):
    """login_required=false is the DEFAULT: the admin API is open - anyone
    who can reach the page reads AND edits without a session or CSRF token,
    and the change persists like any admin write. The password panel keeps
    its own current-password guard, signing in still works, and a
    signed-in browser keeps the CSRF guarantee."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])              # default: not required
    assert cfg.settings.login_required is False
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        # anonymous reads
        assert (await c.get("/admin/api/overview")).status_code == 200
        # anonymous writes: no session cookie, no CSRF header at all
        new_b = {"id": "s9", "name": "Server 9", "base_url": "http://192.0.2.99:3070/v1",
                 "models": [MODEL], "slots": 1}
        r = await c.post("/admin/api/backends", json=new_b)
        assert r.status_code == 200
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert any(b["id"] == "s9" for b in on_disk["backends"])
        r = await c.patch("/admin/api/settings", json={"best_order": ["a"]})
        assert r.status_code == 200
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["best_order"] == ["a"]
        r = await c.delete("/admin/api/backends/s9")
        assert r.status_code == 200

        # the password panel keeps its own guard even anonymously: a stored
        # hash + missing/wrong current_password is still a 400
        r = await c.post("/admin/api/password",
                         json={"new_password": "another-secret-1"})
        assert r.status_code == 400
        r = await c.post("/admin/api/password",
                         json={"new_password": "another-secret-1",
                               "current_password": ADMIN_PW})
        assert r.status_code == 200

        # /_view carries the mode so the dashboard chrome can adapt
        v = (await c.get("/_view")).json()
        assert v["settings"]["login_required"] is False

        # signing in still works in open mode ...
        r = await c.post("/admin/login", json={"password": "another-secret-1"})
        assert r.status_code == 200
        csrf = r.json()["csrf"]
        # ... and a SIGNED-IN browser keeps the CSRF rule: mutation without
        # the header is refused even though anonymous callers bypass it
        r = await c.post("/admin/api/backends", json=new_b)
        assert r.status_code == 403
        r = await c.post("/admin/api/backends", json=new_b,
                         headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200


async def test_admin_seed_edit_reseeds_divergence_latch(fake_launcher,
                                                        waypoint_launcher,
                                                        tmp_path):
    """0.8.17: a seed edit through the admin door re-evaluates the
    divergence latch (Learner.reseed) - the latch is edge-triggered on
    observations, but a disabled backend never generates one, so the
    stale-seed tag must not survive the operator's correction."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    # latch the dashboard tag: learned ~4008 tok/s against seed 10
    appobj.learner.record_request("a", prompt_tokens=1000, output_tokens=100,
                                  prefill_s=0.05, decode_s=0.32,
                                  seed_prefill_tps=10.0)
    assert appobj.learner.snapshot()["a"]["seed_divergence"]
    # the operator corrects the seed through the admin door (open mode:
    # no session or CSRF needed) - no request ever reaches the backend
    async with _client(base) as c:
        r = await c.patch("/admin/api/backends/a",
                          json={"seed_prefill_tps": 4000.0})
    assert r.status_code == 200
    assert appobj.learner.snapshot()["a"]["seed_divergence"] == []
    # and the correction landed in the live config + on disk
    assert appobj.config.backend("a").seed_prefill_tps == 4000.0
    on_disk = json.loads(
        open(str(tmp_path / "config.json"), encoding="utf-8").read())
    rec = next(x for x in on_disk["backends"] if x["id"] == "a")
    assert rec["seed_prefill_tps"] == 4000.0



async def test_admin_mutations_are_same_origin_and_json_only(
        fake_launcher, waypoint_launcher, tmp_path):
    """Cross-site gate on /admin POST/PATCH/DELETE (0.6.21): an Origin
    naming another host:port is another page driving this dashboard - 403,
    scheme ignored. No Origin = non-browser caller, allowed. A body must
    declare application/json (forms/text-plain are the no-preflight CSRF
    shapes). /v1 and key handling are untouched."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])   # open mode: the guard is the only gate
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)
    host = base.split("://", 1)[1]                    # 127.0.0.1:PORT
    other_port = host.rsplit(":", 1)[0] + ":1"        # same host, wrong port
    new_b = {"id": "s9", "name": "Server 9",
             "base_url": "http://192.0.2.99:3070/v1",
             "models": [MODEL], "slots": 1}

    async with _client(base) as c:
        # another host, another port on our host, sandboxed "null" origin,
        # and a malformed (out-of-range) port that must fail closed
        for origin in ("http://evil.example", f"http://{other_port}",
                       "https://evil.example", "null",
                       f"http://{host}:99999"):
            r = await c.post("/admin/api/backends", json=new_b,
                             headers={"Origin": origin})
            assert r.status_code == 403, origin
            assert "cross-site" in r.json()["error"]
        # the gate covers every mutation verb and the login/logout routes
        r = await c.patch("/admin/api/settings", json={"best_order": ["a"]},
                          headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
        r = await c.delete("/admin/api/backends/s9",
                           headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
        r = await c.post("/admin/login", json={"password": ADMIN_PW},
                         headers={"Origin": "http://evil.example"})
        assert r.status_code == 403
        r = await c.post("/admin/logout", json={},
                         headers={"Origin": "http://evil.example"})
        assert r.status_code == 403

        # scheme ignored: http and https of the SAME host:port both pass
        r = await c.post("/admin/api/backends", json=new_b,
                         headers={"Origin": f"https://{host}"})
        assert r.status_code == 200
        # a bodyless mutation needs no content type
        r = await c.delete("/admin/api/backends/s9",
                           headers={"Origin": f"http://{host}"})
        assert r.status_code == 200

        # a body must be JSON: text/plain and no content type at all are the
        # classic no-preflight CSRF shapes
        r = await c.post("/admin/api/backends", content=json.dumps(new_b),
                         headers={"Content-Type": "text/plain",
                                  "Origin": f"http://{host}"})
        assert r.status_code == 403
        r = await c.post("/admin/api/backends", content=json.dumps(new_b),
                         headers={"Origin": f"http://{host}"})
        assert r.status_code == 403
        # charset suffix on the JSON type is fine
        r = await c.post("/admin/api/backends", content=json.dumps(new_b),
                         headers={"Content-Type": "application/json; charset=utf-8",
                                  "Origin": f"http://{host}"})
        assert r.status_code == 200
        await c.delete("/admin/api/backends/s9")

        # no Origin at all: scripts and curl keep working (open mode)
        r = await c.post("/admin/api/backends", json=new_b)
        assert r.status_code == 200
        await c.delete("/admin/api/backends/s9")

        # GETs are never gated, and /v1 is untouched by this guard
        assert (await c.get("/admin/api/overview",
                            headers={"Origin": "http://evil.example"})
                ).status_code == 200
        r = await c.get("/v1/models",
                        headers={"Origin": "http://evil.example",
                                 "Authorization": f"Bearer {API_KEY}"})
        assert r.status_code == 200


async def test_admin_backends_auto_manual_semantics(fake_launcher,
                                                    waypoint_launcher, tmp_path):
    """0.3.5 admin API: a value sent via POST/PATCH pins the field (manual),
    a null resets it to auto. GET carries explicit/detected/effective so the
    dashboard can badge every field; auto fields never enter config.json,
    and DELETE purges detected facts along with the learned stats."""
    a = fake_launcher(images=True, idle_unload=1500.0)
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)          # untracked backend -> full record (old shape)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    def on_disk():
        return json.loads(open(cfg_path, encoding="utf-8").read())["backends"]

    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}

        # wait for the engine's facts to land via detection (health feed +
        # first discovery cycle; fast cadence in tests)
        b = {}
        for _ in range(50):
            b = next(x for x in (await c.get("/admin/api/backends")).json()
                     if x["id"] == "a")
            if b.get("detected", {}).get("vision"):
                break
            await asyncio.sleep(0.1)
        assert b["detected"]["vision"] is True
        assert b["detected"]["idle_unload_s"] == 1500.0
        assert b["effective"]["vision"] is True     # auto: detection fills it
        assert "_explicit" not in b, "private state must never serialize"

        # PATCH a value: pins the field - manual beats the detected report
        r = await c.patch("/admin/api/backends/a", json={"vision": False},
                          headers=hdrs)
        assert r.status_code == 200
        b = next(x for x in (await c.get("/admin/api/backends")).json()
                 if x["id"] == "a")
        assert "vision" in b["explicit"]
        assert b["effective"]["vision"] is False
        rec = next(x for x in on_disk() if x["id"] == "a")
        assert rec["vision"] is False               # persisted as manual
        assert "max_context" not in rec             # auto stays out of the file

        # PATCH null: reset to auto - detection fills it again, the pin
        # leaves the saved record
        r = await c.patch("/admin/api/backends/a", json={"vision": None},
                          headers=hdrs)
        assert r.status_code == 200
        b = next(x for x in (await c.get("/admin/api/backends")).json()
                 if x["id"] == "a")
        assert "vision" not in b["explicit"]
        assert b["effective"]["vision"] is True
        rec = next(x for x in on_disk() if x["id"] == "a")
        assert "vision" not in rec

        # POST: values pin, nulls stay auto (dashboard auto-toggles)
        new_b = {"id": "s9", "name": "Server 9", "base_url": "http://192.0.2.99:3071/v1",
                 "models": None, "max_context": 8192}
        r = await c.post("/admin/api/backends", json=new_b, headers=hdrs)
        assert r.status_code == 200
        b9 = next(x for x in (await c.get("/admin/api/backends")).json()
                  if x["id"] == "s9")
        assert "max_context" in b9["explicit"]
        assert "models" not in b9["explicit"]       # null = auto
        assert b9["models"] == []                   # constructor default, not None
        rec9 = next(x for x in on_disk() if x["id"] == "s9")
        assert rec9["max_context"] == 8192
        assert "models" not in rec9 and "slots" not in rec9

        # DELETE purges detected facts along with learned stats
        r = await c.delete("/admin/api/backends/s9", headers=hdrs)
        assert r.status_code == 200
        assert appobj.detected.get("s9") == {}


async def test_malformed_json_is_400_not_500(fake_launcher, waypoint_launcher,
                                             tmp_path):
    """A broken request body must get a clean 400, not an unhandled
    JSONDecodeError 500 with a stack trace (0.3.3 hardening)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        # /admin/login
        r = await c.post("/admin/login", content=b"{password: nope}",
                         headers={"Content-Type": "application/json"})
        assert r.status_code == 400
        assert "invalid JSON" in r.json()["error"]

        # authenticated admin write endpoints: auth + CSRF pass, body is junk
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        h = {"X-CSRF-Token": csrf, "Content-Type": "application/json"}
        for method, path in (("POST", "/admin/api/backends"),
                             ("PATCH", "/admin/api/backends/a"),
                             ("PATCH", "/admin/api/settings"),
                             ("POST", "/admin/api/password")):
            r = await c.request(method, path, content=b"not json at all",
                                headers=h)
            assert r.status_code == 400, f"{path}: {r.status_code} {r.text[:80]}"
            assert "invalid JSON" in r.json()["error"]

        # /v1 keeps its own guard (already present before 0.3.3)
        r = await c.post("/v1/chat/completions", content=b"{",
                         headers={"Authorization": f"Bearer {API_KEY}",
                                  "Content-Type": "application/json"})
        assert r.status_code == 400


async def test_wrong_shape_bodies_are_400_not_500(fake_launcher, waypoint_launcher,
                                                  tmp_path):
    """Valid JSON with the wrong shape used to crash: a non-object top level
    hit body.get on a list/str, junk messages hit .get on non-dicts, junk
    max_tokens hit float(), NaN/Infinity poisoned the ETA, and a dict model
    was unhashable downstream. All must be clean 400s (0.3.6 hardening)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)
    chat_h = {"Authorization": f"Bearer {API_KEY}",
              "Content-Type": "application/json"}

    async with _client(base) as c:
        # /v1/chat/completions: top-level non-object
        for raw in (b"[1, 2]", b'"text"', b"42", b"null", b"true"):
            r = await c.post("/v1/chat/completions", content=raw, headers=chat_h)
            assert r.status_code == 400, f"{raw!r}: {r.status_code} {r.text[:80]}"
            assert "object" in r.json()["error"]["message"]

        # field-level shape guards
        for field, val in (("messages", "not-a-list"),
                           ("messages", {"role": "user"}),
                           ("model", {"name": "x"}),
                           ("max_tokens", "lots"),
                           ("max_tokens", {"n": 1}),
                           ("max_tokens", True),
                           ("max_tokens", -5)):
            body = chat_body()
            body[field] = val
            r = await c.post("/v1/chat/completions", json=body, headers=chat_h)
            assert r.status_code == 400, \
                f"{field}={val!r}: {r.status_code} {r.text[:80]}"

        # NaN / Infinity: Python's json module parses these literals
        for literal in ("NaN", "Infinity"):
            raw = ('{"model": "%s", "messages": [], "max_tokens": %s}'
                   % (MODEL, literal)).encode()
            r = await c.post("/v1/chat/completions", content=raw, headers=chat_h)
            assert r.status_code == 400, f"{literal}: {r.status_code} {r.text[:80]}"

        # admin endpoints: valid JSON, wrong shape
        r = await c.post("/admin/login", json=[1, 2])
        assert r.status_code == 400
        assert "object" in r.json()["error"]
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        h = {"X-CSRF-Token": csrf, "Content-Type": "application/json"}
        for method, path in (("POST", "/admin/api/backends"),
                             ("PATCH", "/admin/api/backends/a"),
                             ("PATCH", "/admin/api/settings"),
                             ("POST", "/admin/api/password")):
            r = await c.request(method, path, content=b"[1, 2]", headers=h)
            assert r.status_code == 400, f"{path}: {r.status_code} {r.text[:80]}"
            assert "object" in r.json()["error"]

        # non-string new_password must not crash the hash step
        r = await c.post("/admin/api/password",
                         json={"new_password": 123, "current_password": ADMIN_PW},
                         headers=h)
        assert r.status_code == 400


async def test_admin_session_persists_slides_and_logout_kills(
        fake_launcher, waypoint_launcher, tmp_path):
    """The cookie carries max-age so it survives browser restarts, activity
    slides the server-side expiry forward, and logout ends the session for
    real (session dropped, cookie cleared)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], login_required=True)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        assert r.status_code == 200
        assert "604800" in r.headers["set-cookie"], \
            "cookie must outlive a browser restart (7 days)"

        # activity slides the expiry forward
        (exp0,) = appobj.sessions.values()
        await asyncio.sleep(0.01)
        assert (await c.get("/admin/api/overview")).status_code == 200
        (exp1,) = appobj.sessions.values()
        assert exp1 > exp0

        # logout: session dropped, cookie cleared, admin API refuses
        r = await c.post("/admin/logout")
        assert r.status_code == 200
        assert not appobj.sessions
        assert "max-age=0" in r.headers["set-cookie"].lower()
        assert (await c.get("/admin/api/overview")).status_code == 401

        # a fresh login still works afterwards
        assert (await c.post("/admin/login", json={"password": ADMIN_PW})).status_code == 200
        assert (await c.get("/admin/api/overview")).status_code == 200


async def test_public_view_is_readable_and_redacted(fake_launcher, waypoint_launcher, tmp_path):
    """/_view feeds the logged-out dashboard: no session needed, but every
    scrap of key material must stay server-side."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], login_required=True)
    cfg.backends[0].api_key = "sk-upstream-secret"
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, _app = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.get("/_view")
        assert r.status_code == 200
        v = r.json()
        assert [b["id"] for b in v["backend_list"]] == ["a"]
        assert v["settings"]["default_model"] == MODEL
        # no secrets anywhere in the payload
        assert API_KEY not in r.text
        assert "sk-upstream-secret" not in r.text
        assert ADMIN_PW not in r.text
        assert v["backend_list"][0]["api_key"] == ""
        assert "api_key_env" not in v["backend_list"][0]
        # key values are never exposed publicly, not even a prefix: a short
        # key's first characters would be the whole key
        assert v["settings"]["api_keys"] == ["(hidden)"]
        # and the admin API still demands a session for the same data
        assert (await c.get("/admin/api/overview")).status_code == 401


async def test_public_view_carries_shadow_summary(fake_launcher, waypoint_launcher,
                                                  tmp_path):
    """/_view carries the shadow comparison rollup (0.8.15): aggregate
    counters + backend ids only - both already public in this feed. An
    unsupported name is listed as such, never compared."""
    a = fake_launcher()
    b = fake_launcher()
    cfg = make_config([H("a", a, 100), H("b", b, 80)],
                      shadow_strategies=["round_robin", "fixed_priority",
                                         "chaos"])
    base, _app = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/v1/chat/completions", json=chat_body(),
                         headers=auth())
        assert r.status_code == 200
        v = (await c.get("/_view")).json()
    sh = v["shadow"]
    assert sh["enabled"] == ["round_robin", "fixed_priority"]
    assert sh["unsupported"] == ["chaos"]
    rr = sh["policies"]["round_robin"]
    assert rr["compared"] == 1                     # exactly one dispatch
    assert rr["agreed"] in (0, 1)
    assert rr["agree_pct"] == (100.0 if rr["agreed"] else 0.0)
    assert set(rr["picks"]) <= {"a", "b"}
    fp = sh["policies"]["fixed_priority"]
    assert fp["compared"] == 1
    # empty best_order: quality fallback - both seeded equal quality, the
    # tie resolves to the first candidate, deterministically
    assert fp["picks"] == {"a": 1}


async def test_admin_reset_learned_stats_and_delete_purges(
        fake_launcher, waypoint_launcher, tmp_path):
    """Admin can forget learned speeds per backend or globally; deleting a
    backend purges its learned stats so nothing orphaned survives."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                            str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/v1/chat/completions", json=chat_body(), headers=auth())
        assert r.status_code == 200
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}

        ov = (await c.get("/admin/api/overview")).json()
        assert ov["stats"]["a"]["n_samples"] == 1

        # per-backend forget
        r = await c.delete("/admin/api/stats/a", headers=hdrs)
        assert r.status_code == 200 and r.json()["had_stats"] is True
        ov = (await c.get("/admin/api/overview")).json()
        assert "a" not in ov["stats"]

        # unknown id: fine, there was simply nothing to forget
        r = await c.delete("/admin/api/stats/nope", headers=hdrs)
        assert r.status_code == 200 and r.json()["had_stats"] is False

        # reset everything
        r = await c.post("/v1/chat/completions", json=chat_body(), headers=auth())
        assert r.status_code == 200
        r = await c.post("/admin/api/stats/reset", headers=hdrs, json={})
        assert r.status_code == 200 and r.json()["reset"] >= 1
        ov = (await c.get("/admin/api/overview")).json()
        assert "a" not in ov["stats"]

        # deleting the backend purges its learned stats too
        r = await c.post("/v1/chat/completions", json=chat_body(), headers=auth())
        assert r.status_code == 200
        r = await c.delete("/admin/api/backends/a", headers=hdrs)
        assert r.status_code == 200
        ov = (await c.get("/admin/api/overview")).json()
        assert "a" not in ov["stats"], "deleted backend left orphan learned stats"


async def test_admin_change_password(fake_launcher, waypoint_launcher, tmp_path):
    """Logged-in admin can swap the password: wrong current refused, too-short
    refused, persisted to config.json, old password stops working, and every
    OTHER session is signed out while the changer stays logged in."""
    a = fake_launcher()
    # locked mode: the session-revocation assertions below only mean
    # something when anonymous access is refused
    cfg = make_config([H("a", a, 100)], login_required=True)
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    NEW_PW = "correct-horse-battery"
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        hdrs = {"X-CSRF-Token": csrf}

        # a second browser logs in too - it must be signed out by the change
        async with _client(base) as c2:
            r2 = await c2.post("/admin/login", json={"password": ADMIN_PW})
            assert r2.status_code == 200

            # write without CSRF => refused
            r = await c.post("/admin/api/password",
                             json={"current_password": ADMIN_PW, "new_password": NEW_PW})
            assert r.status_code == 403

            # wrong current password => refused
            r = await c.post("/admin/api/password",
                             json={"current_password": "nope", "new_password": NEW_PW},
                             headers=hdrs)
            assert r.status_code == 400
            # too short => refused
            r = await c.post("/admin/api/password",
                             json={"current_password": ADMIN_PW, "new_password": "short"},
                             headers=hdrs)
            assert r.status_code == 400

            # proper change
            r = await c.post("/admin/api/password",
                             json={"current_password": ADMIN_PW, "new_password": NEW_PW},
                             headers=hdrs)
            assert r.status_code == 200

        # old password no longer works, new one does
        assert (await c.post("/admin/login", json={"password": ADMIN_PW})).status_code == 401
        r = await c.post("/admin/login", json={"password": NEW_PW})
        assert r.status_code == 200

        # the changer's original session survived; the OTHER one was revoked
        assert (await c.get("/admin/api/overview")).status_code == 200
        async with _client(base) as c2:
            r2 = await c2.get("/admin/api/overview")
            assert r2.status_code == 401

        # persisted to disk, and no plaintext anywhere
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        stored = on_disk["settings"]["admin_password_hash"]
        assert stored.startswith("pbkdf2$")
        assert verify_password(NEW_PW, stored)
        assert NEW_PW not in open(cfg_path, encoding="utf-8").read()


async def test_settings_patch_is_all_or_nothing(fake_launcher, waypoint_launcher, tmp_path):
    """Review finding (diff pass #1): the settings PATCH returned 400
    mid-loop, after earlier keys had already been applied in memory - the
    saved file kept the old values while routing used the new ones, and the
    next unrelated save would persist the rejected body. The whole body
    must be valid before ANY key is applied."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        r = await c.patch("/admin/api/settings",
                          json={"best_order": ["a"], "default_model": 42},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 400
        # nothing applied: memory AND the saved file keep the old values
        assert appobj.config.settings.best_order == []
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["best_order"] == []
        assert on_disk["settings"]["default_model"] == MODEL
        # a fully valid body still applies and saves
        r = await c.patch("/admin/api/settings",
                          json={"best_order": ["a"], "default_model": MODEL},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        assert appobj.config.settings.best_order == ["a"]
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["best_order"] == ["a"]


async def test_settings_patch_normalizes_shadow_strategies(
        fake_launcher, waypoint_launcher, tmp_path):
    """The PATCH path setattr's straight onto Settings, bypassing
    __post_init__ - so it must run the same canonicalization the file
    load does: trim, drop empties, de-duplicate (0.8.0 extras validity)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        r = await c.patch("/admin/api/settings",
                          json={"shadow_strategies":
                                [" fixed_priority ", "", "round_robin",
                                 "fixed_priority"]},
                          headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        assert appobj.config.settings.shadow_strategies == \
            ["fixed_priority", "round_robin"]
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["shadow_strategies"] == \
            ["fixed_priority", "round_robin"]


async def test_settings_patch_accepts_any_non_deny_key(
        fake_launcher, waypoint_launcher, tmp_path):
    """The settings door used to be a five-key whitelist; the dashboard's
    Advanced panel edits every Settings key except the denylist. Two
    promises ride together: a key that used to be silently dropped now
    applies AND persists, and a knob copied into a component at
    construction (probe pace, queue bounds, request timeout) takes effect
    through its reconfigure()/attribute path - a bare setattr would not."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])          # probe_interval_s=0.3
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        h = {"X-CSRF-Token": csrf}
        # component knob, numeric-string coercion at the same door
        r = await c.patch("/admin/api/settings",
                          json={"probe_interval_s": "1.5"}, headers=h)
        assert r.status_code == 200
        assert appobj.config.settings.probe_interval_s == 1.5
        assert appobj.prober.interval == 1.5        # effective, not just stored
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["probe_interval_s"] == 1.5
        # router + proxy knobs through the same refresh path
        r = await c.patch("/admin/api/settings",
                          json={"queue_deadline_margin": 2.0,
                                "request_timeout_s": 30}, headers=h)
        assert r.status_code == 200
        assert appobj.router.queue_deadline_margin == 2.0
        assert appobj.proxy.client.timeout.read == 30.0
        # a startup-bound key: saved, and the event says restart
        r = await c.patch("/admin/api/settings",
                          json={"listen_port": 4011}, headers=h)
        assert r.status_code == 200
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["listen_port"] == 4011
        texts = [e["text"] for e in appobj.events.recent(100)]
        assert any("listen_port" in t and "restart to rebind" in t
                   for t in texts)


async def test_settings_patch_rejects_unknown_and_deny_keys(
        fake_launcher, waypoint_launcher, tmp_path):
    """The whitelist is gone, but the door is not: an unknown key is a
    typo that must never pass silently, and the denylist (api_keys,
    admin_password_hash) keeps its dedicated endpoints. All-or-nothing
    still holds across the whole widened body."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])          # probe_interval_s=0.3
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        h = {"X-CSRF-Token": csrf}
        # unknown key next to a valid one: 400, and the valid key did NOT
        # apply (memory and file keep the old value)
        r = await c.patch("/admin/api/settings",
                          json={"probe_interval_s": 2.0, "nope": 1},
                          headers=h)
        assert r.status_code == 400
        assert "unknown setting: nope" in r.json()["error"]
        assert appobj.config.settings.probe_interval_s == 0.3
        # denylist: refused here, pointed at the dedicated flow
        r = await c.patch("/admin/api/settings",
                          json={"api_keys": ["x"]}, headers=h)
        assert r.status_code == 400
        assert "own endpoint" in r.json()["error"]
        r = await c.patch("/admin/api/settings",
                          json={"admin_password_hash": "x"}, headers=h)
        assert r.status_code == 400
        assert "own endpoint" in r.json()["error"]
        # bad type named at the door, nothing applied
        r = await c.patch("/admin/api/settings",
                          json={"listen_port": "abc"}, headers=h)
        assert r.status_code == 400
        assert "listen_port" in r.json()["error"]
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["listen_port"] == 4010
        # the stored keys survived the refused attempts untouched
        assert appobj.config.settings.api_keys == [API_KEY]
        assert appobj.config.settings.admin_password_hash


async def test_settings_schema_route(fake_launcher, waypoint_launcher,
                                     tmp_path):
    """The Advanced panel's metadata rides an admin-gated route: the
    auto-treatment fields with control types, never the rich keys (they
    have hand-built controls) and never the denylist. Gated exactly like
    the rest of the admin API."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.get("/admin/api/settings/schema")
        assert r.status_code == 200
        schema = r.json()["schema"]
        keys = [f["key"] for sec in schema for f in sec["fields"]]
        assert "probe_interval_s" in keys and "listen_port" in keys
        assert "default_model" not in keys       # rich: hand-built control
        assert "api_keys" not in keys            # deny: dedicated flow
        assert "admin_password_hash" not in keys
        # every schema field is editable through the settings door
        from wp.config import SETTINGS_DENY
        from dataclasses import fields as dc_fields
        editable = {f.name for f in dc_fields(Settings)} - SETTINGS_DENY
        assert set(keys) <= editable
        # restart flags land on exactly the startup-bound listener keys
        restarts = {f["key"] for sec in schema for f in sec["fields"]
                    if f["restart"]}
        assert restarts == {"listen_host", "listen_port"}
        # the route carries each field's dataclass default (the panel's
        # reset-to-defaults source of truth), never a live value
        defaults = {f["key"]: f["default"] for sec in schema for f in sec["fields"]}
        assert defaults["listen_port"] == 4010
        assert defaults["probe_interval_s"] == 0.5   # dataclass, not cfg's 0.3


async def test_settings_schema_route_gated_when_login_required(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], login_required=True)
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.get("/admin/api/settings/schema")
        assert r.status_code == 401
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        assert r.status_code == 200
        r = await c.get("/admin/api/settings/schema")
        assert r.status_code == 200


async def test_settings_and_config_editor_stay_in_sync(
        fake_launcher, waypoint_launcher, tmp_path):
    """Both dashboard doors write the same config file but read back
    through different feeds: the editor box renders /admin/api/config
    (raw text), the Advanced panel refills from the /_view settings
    feed. Each save must be visible on the other side's feed, or one
    panel shows stale values until a manual refresh:
      PATCH /admin/api/settings -> new text on /admin/api/config
      POST  /admin/api/config   -> new values in /_view settings
    (The dashboard's own wiring - tick() re-fetching both after either
    save, dirty-box guards - is DOM behaviour verified in the browser;
    this pins the server-side contract underneath it.)"""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])          # probe_interval_s=0.3
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        h = {"X-CSRF-Token": csrf}

        # --- Advanced panel save -> editor's raw-text feed + panel feed
        r = await c.patch("/admin/api/settings",
                          json={"stickiness_ttl_s": 1234.0}, headers=h)
        assert r.status_code == 200
        r = await c.get("/admin/api/config")
        text = json.loads(r.json()["config"])
        assert text["settings"]["stickiness_ttl_s"] == 1234.0
        r = await c.get("/_view")
        assert r.json()["settings"]["stickiness_ttl_s"] == 1234.0

        # --- editor save -> panel's feed (and the file on disk)
        text["settings"]["probe_interval_s"] = 2.5
        r = await c.post("/admin/api/config",
                         json={"config": json.dumps(text, indent=2)},
                         headers=h)
        assert r.status_code == 200 and r.json()["ok"] is True
        r = await c.get("/_view")
        assert r.json()["settings"]["probe_interval_s"] == 2.5
        r = await c.get("/admin/api/config")
        again = json.loads(r.json()["config"])
        assert again["settings"]["probe_interval_s"] == 2.5
        on_disk = json.loads(open(cfg_path, encoding="utf-8").read())
        assert on_disk["settings"]["probe_interval_s"] == 2.5


# ---------- robustness against admin actions mid-request (hunter finding B) ----------

async def test_delete_backend_midflight_still_serves(fake_launcher, waypoint_launcher, tmp_path):
    """Hunter finding B (HIGH): DELETE purged the backend's state while a
    request was in flight; the completion then called note_success on the
    missing state -> KeyError escaped the handler and the client got a bare
    500 although the engine had served the full completion. The post-
    response learning pass also re-created the stats row DELETE had just
    purged - an orphan that survived every restart."""
    import sqlite3
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    db_path = str(tmp_path / "db.sqlite")
    base, appobj = waypoint_launcher(cfg, db_path, cfg_path)

    async with _client(base) as c:
        # stretch generation so the request is still in flight at DELETE time
        await a.lever(c, slow_s=1.5)
        task = asyncio.create_task(
            c.post("/v1/chat/completions", json=chat_body(), headers=auth()))
        # wait until the engine is really generating, then pull the rug out
        for _ in range(100):
            if (await a.state(c))["inflight"]:
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("request never reached the engine")
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        csrf = r.json()["csrf"]
        r = await c.delete("/admin/api/backends/a",
                           headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        r = await task
        # the engine served it: bookkeeping must not turn that into a 500
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"]

    # and the learning pass must not re-create the purged row
    db = sqlite3.connect(db_path)
    rows = db.execute("SELECT backend_id FROM stats").fetchall()
    db.close()
    assert rows == []


# ---------- robustness of the auth/CSRF surface (full-codebase audit F1/F5) ----------

async def test_nonascii_bearer_token_gets_clean_401(fake_launcher, waypoint_launcher, tmp_path):
    """Regression (audit F1): hmac.compare_digest raises TypeError on
    non-ASCII str, so one client that mis-decodes its key file (any non-ASCII
    byte in the Bearer token) turned every /v1 call into a 500 instead of a
    clean 401. Raw UTF-8 bytes on the wire reproduce it exactly."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, _app = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                   str(tmp_path / "config.json"))
    bad_auth = {"Authorization": ("Bearer clé-ferrée").encode("utf-8")}
    async with _client(base) as c:
        r = await c.get("/v1/models", headers=bad_auth)
        assert r.status_code == 401
        r = await c.post("/v1/chat/completions", json=chat_body(),
                         headers=bad_auth)
        assert r.status_code == 401
        # the valid key still works right after
        r = await c.get("/v1/models", headers=auth())
        assert r.status_code == 200


async def test_nonascii_csrf_header_gets_clean_403(fake_launcher, waypoint_launcher, tmp_path):
    """Same bug class on the admin CSRF compare: a non-ASCII X-CSRF-Token
    header raised TypeError (500) instead of the intended 403."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, _app = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                   str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        assert r.status_code == 200
        r = await c.post("/admin/api/backends/s9",
                         headers={"X-CSRF-Token": "ünïcödé".encode("utf-8")},
                         json={"id": "s9", "name": "S9", "base_url": "http://s9/v1"})
        assert r.status_code == 403


async def test_admin_sessions_swept_when_store_grows(fake_launcher, waypoint_launcher, tmp_path):
    """Regression (audit F5): sessions were only popped on logout, so every
    browser that vanished leaked an entry forever. Once the store grows past
    the sweep threshold, expired entries must be dropped - and the live
    session must survive the sweep."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        token = r.json()["csrf"]
        # 300 dead sessions (expired long ago) + the live one
        for i in range(300):
            appobj.sessions[f"dead-{i}"] = time.time() - 10
        assert len(appobj.sessions) == 301
        r = await c.get("/admin/api/overview")     # touches _admin_authed -> sweep
        assert r.status_code == 200
        assert token in appobj.sessions            # live session kept
        assert len(appobj.sessions) == 1           # expired ones swept
