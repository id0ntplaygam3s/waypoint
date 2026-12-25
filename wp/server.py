"""Waypoint server: OpenAI-compatible API + admin API + dashboard.

Auth model (approval change 8):
  /v1/*        - Bearer API key (settings.api_keys)
  /admin/*     - dashboard session (password login -> HttpOnly cookie + CSRF header)
  /_status     - unauthenticated minimal liveness (no secrets)
  /_view       - unauthenticated read-only dashboard data (all key material redacted)

settings.login_required (default false, WP_LOGIN_REQUIRED env): when false the
/admin/* API is open - anyone who can reach the page may edit. Signed-in
sessions keep the CSRF guarantee in either mode; client /v1/* keys are
unaffected. In both modes, admin mutations (POST/PATCH/DELETE under /admin)
additionally require a same-origin Origin header (host:port must match the
request's Host, scheme ignored; no Origin = non-browser caller, allowed) and
an application/json content type when a body is present.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import os
import secrets
import time
from contextlib import asynccontextmanager
from urllib.parse import urlparse

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from . import __version__
from .backends import BackendState, Prober
from .config import AUTO_FIELDS, Backend, Config, _coerce_field
from .discovery import Detected, Discoverer
from .engines import PROFILES as ENGINE_PROFILES, family_from_service
from .events import EventLog
from .occupancy import OccupancyMonitor, live_now
from .proxy import Proxy
from .router import Router
from .stats import Learner
from .thermal import ThermalGuard

log = logging.getLogger("waypoint")

DASHBOARD_DIR = os.path.join(os.path.dirname(__file__), "dashboard")
MIN_PASSWORD_LEN = 8
SESSION_TTL_S = 7 * 86400          # admin session lifetime; slides on activity


# re-exported so existing `from wp.server import hash_password` keeps working
from .passwd import hash_password, verify_password  # noqa: E402,F401


def _backend_dict(b: Backend, public: bool, st: BackendState | None = None) -> dict:
    """Backend fields safe to return. The direct key never leaves the server
    (admins get "" so a blank form field means 'keep existing'); the public
    logged-out view also drops the env-var name.

    With a state attached, the auto/manual bookkeeping rides along so the
    dashboard can badge every field and warn on divergence:
      explicit  - fields pinned by the user (config file / dashboard form)
      detected  - what the engine reports (AUTO fields only)
      effective - what routing actually uses (manual > detected > default)
    Private attributes (_explicit, ...) never serialize."""
    d = {k: v for k, v in b.__dict__.items() if not k.startswith("_")}
    d["api_key"] = ""
    if public:
        d.pop("api_key_env", None)
    # family badge (0.7.0; 0.7.1 self-reported service): manual engine pin
    # wins; then the engine's own /health service string - first-party
    # identity, exact family-id match, captured by the prober into
    # st.observed - which outranks shape inference because llama.cpp
    # derivatives serve the same /props shape; then the fingerprint
    # discovery stored. Display-only - routing never reads it.
    fam = (b.engine or "").strip()
    if not fam and st is not None:
        fam = family_from_service((st.observed or {}).get("service", ""))
    if not fam and st is not None:
        fam = (st.detected or {}).get("family", "")
    d["family"] = fam
    d["family_label"] = (ENGINE_PROFILES[fam].label
                         if fam in ENGINE_PROFILES else fam)
    if st is not None:
        d["explicit"] = sorted(b._explicit or [])
        det = st.detected or {}
        d["detected"] = {k: v for k, v in det.items() if k in AUTO_FIELDS}
        d["effective"] = {f: st.eff(f) for f in AUTO_FIELDS}
        # live thermal picture (0.4.5): last reading + guard latch. These
        # are runtime facts, not config - they never round-trip through a
        # PATCH (the dataclass fields above carry the user's intent only).
        d["temp_c"] = st.temp_c
        d["thermal_hold"] = st.thermal_hold
        # Hardware facts from the same /metrics poll (0.6.9): display-only,
        # same confidentiality class as temp_c - safe on the public feed.
        # gpus is the per-card array (None on flat-shape engines).
        d["gpus"] = st.gpus_detail
        d["cpu_pct"] = st.cpu_pct
        d["ram_used"] = st.ram_used
        d["ram_total"] = st.ram_total
        d["gpu_util"] = st.gpu_util
        d["vram_used"] = st.vram_used
        d["vram_total"] = st.vram_total
        d["power_w"] = st.power_w
        d["gpu_count"] = st.gpu_count
        # engine-reported occupancy (opt-in poll): last reading, raw engine
        # state string, when it was read (age), and the recent-job duration
        # median the router prices invisible work with. The router acts on
        # it through occupancy.busy_now() (age-gated); the dashboard shows
        # the raw picture.
        d["occ_busy"] = st.occ_busy
        d["occ_state"] = st.occ_state
        d["occ_seen"] = st.occ_seen
        d["occ_median_s"] = st.occ_median_s
    return d


class _BadBody(ValueError):
    """Valid JSON but wrong shape (a bare list/string/number where an object
    belongs). Subclasses ValueError so the admin endpoints' existing guards
    keep working unchanged."""


def _same_host_port(origin: str, host: str) -> bool:
    """True when an Origin header names the same host:port as the request's
    Host header. The scheme is ignored on purpose (an operator reaches the
    dashboard over http or https interchangeably - what matters is that the
    page came from THIS server, not another origin). Browsers omit the port
    when it is the scheme default and so does Host, so portless matches
    portless; any stated ports must be equal. Malformed values never match."""
    try:
        o = urlparse(origin if "://" in origin else "//" + origin)
        h = urlparse("//" + host)
        # .hostname / .port raise ValueError on malformed input (non-numeric
        # or out-of-range ports) - read them inside the try so bad headers
        # fail closed as "no match" instead of crashing the handler
        ok = (o.hostname and h.hostname and o.port == h.port)
    except ValueError:
        return False
    return bool(ok)


async def _admin_guard(request) -> Response | None:
    """Same-origin + JSON-content-type gate for admin mutations (the
    /admin routes' POST/PATCH/DELETE). Returns the refusing response, or
    None when the request may proceed.

    Browsers always attach Origin to cross-site fetches and form posts -
    whatever the mode - so an Origin naming another host:port is another
    page trying to drive this dashboard: 403. Requests WITHOUT Origin are
    not browser-driven (curl, scripts, tests) and carry no cookie a third
    party could ride, so they pass. A body must then declare
    application/json: form/urlencoded/text-plain posts are the classic
    no-preflight CSRF shapes, and JSON forces a CORS preflight an attacker
    page cannot pass anyway."""
    if request.method not in ("POST", "PATCH", "DELETE"):
        return None
    origin = request.headers.get("origin", "")
    if origin and not _same_host_port(origin, request.headers.get("host", "")):
        return JSONResponse({"error": "cross-site request blocked"},
                            status_code=403)
    body = await request.body()   # cached by Starlette; handlers still read it
    if body:
        ctype = request.headers.get("content-type", "")
        if ctype.split(";", 1)[0].strip().lower() != "application/json":
            return JSONResponse({"error": "admin mutations require "
                                          "application/json bodies"},
                                status_code=403)
    return None


def _as_obj(data) -> dict:
    """Every JSON request body must be an object. A non-object top level
    crashed handlers with AttributeError/TypeError (500 + connection churn
    on keep-alive pools); raise _BadBody so callers answer a clean 400."""
    if not isinstance(data, dict):
        raise _BadBody("JSON body must be an object")
    return data


def _check_chat_shape(body: dict) -> None:
    """Field-level guards for /v1/chat/completions. Each of these used to
    reach the proxy and die there (500 / reset / queue timeout) or poison
    scheduling: 'model' must be a string (a dict is unhashable downstream),
    'messages' must be a list, token caps must be finite non-negative
    numbers - Python's JSON parses NaN/Infinity, which break ETA math."""
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise _BadBody("'model' must be a string")
    msgs = body.get("messages")
    if msgs is not None and not isinstance(msgs, list):
        raise _BadBody("'messages' must be a list of message objects")
    for field in ("max_tokens", "max_completion_tokens"):
        v = body.get(field)
        if v is None:
            continue
        if (isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) or v < 0):
            raise _BadBody(f"'{field}' must be a finite non-negative number")


class App:
    def __init__(self, config: Config, db_path: str = "waypoint.db"):
        self.config = config
        self.learner = Learner(db_path)
        # engine-reported facts (0.3.5 auto-discovery): own SQLite table in
        # the same state DB, persisted separately from config.json
        self.detected = Detected(db_path)
        self.states: dict[str, BackendState] = {}
        self._sync_backends()
        self.router = Router(config, self.states, self.learner,
                             max_queue_wait_s=config.settings.queue_max_wait_s,
                             divert_wait_s=config.settings.divert_wait_s,
                             divert_slop=config.settings.divert_slop,
                             queue_deadline_margin=config.settings.queue_deadline_margin,
                             queue_ceiling_s=config.settings.queue_ceiling_s,
                             queue_stall_limit_s=config.settings.queue_stall_limit_s)
        self.prober = Prober(self.states, interval=config.settings.probe_interval_s,
                             timeout=config.settings.probe_timeout_s,
                             strikes=config.settings.probe_fail_strikes,
                             idle_interval=config.settings.probe_idle_interval_s,
                             on_event=self._on_state_change,
                             on_cold_load=self._on_cold_load,
                             detected=self.detected)
        # slow metadata poller (/props, /v1/models); interval 0 disables it
        self.discoverer = Discoverer(self.states, self.detected,
                                     interval=config.settings.discover_interval_s,
                                     timeout=config.settings.probe_timeout_s)
        # GPU temperature poll + optional thermal guard (0.4.5, widened
        # 0.6.8): every enabled backend is polled for its temp on the slow
        # cadence (fleet-wide display on the overview); the hysteresis
        # latch that holds hot boxes out of routing is opt-in per backend
        # (thermal_guard). Interval 0 makes it a no-op.
        self.thermal = ThermalGuard(self.states,
                                    interval=config.settings.thermal_interval_s)
        # engine-reported occupancy poll (opt-in): reads each backend's
        # /metrics live block so work that bypassed the gateway (direct
        # client traffic) is visible to routing. Interval 0 keeps the
        # slot-blind picture, exactly the pre-feature behavior. A busy-count
        # move re-pumps the queue: a drained engine must release waiters.
        self.occupancy = OccupancyMonitor(
            self.states,
            interval=config.settings.occupancy_interval_s,
            on_change=self._on_occupancy_change)
        self.proxy = Proxy(config, self.states, self.router, self.learner,
                           prober=self.prober)
        self.sessions: dict[str, float] = {}     # token -> expiry
        # operational event ring for the dashboard (0.6.0): state
        # transitions + admin config changes. Runtime-only, secret-free.
        self.events = EventLog()
        self.app = self._build_app()

    def _new_state(self, b: Backend) -> BackendState:
        # the detected view is the store's own live dict: discovery and the
        # health feed update it in place, eff() sees it with zero sync code
        return BackendState(backend=b, detected=self.detected.facts_for(b.id))

    def _sync_backends(self) -> None:
        for b in self.config.backends:
            if b.id not in self.states:
                self.states[b.id] = self._new_state(b)

    async def _on_state_change(self, backend_id: str, old, new) -> None:
        log.info("backend %s: %s -> %s", backend_id, old, new)
        # events table feed (0.6.0): every transition - sleep/wake,
        # offline/online, enabled/disabled - lands here through the
        # prober's _set_state hook. State NAMES only: never probe error
        # text (it can carry URLs or engine details) into the public log.
        self.events.add("state", f"{old.value} → {new.value}",
                        backend=backend_id, frm=old.value, to=new.value)
        await self.router.on_event("state_change", f"{backend_id}:{new}")

    async def _on_occupancy_change(self, backend_id: str, busy: int,
                                   state) -> None:
        """The engine's busy count moved (occupancy poll): re-evaluate the
        queue. Up means waiters keep their places with a re-priced residue;
        down means a drained engine can take the next job now - without
        this pump, a waiter would sit until some unrelated event woke it."""
        log.debug("occupancy %s: %d busy (%s)", backend_id, busy, state)
        await self.router.on_event("occupancy_change", f"{backend_id}:{busy}")

    def _on_cold_load(self, backend_id: str, load_s: float) -> None:
        """Prober timed an idle->loaded wake it did not dispatch itself
        (external client, scheduler, manual use): feed it to the learner."""
        st = self.states.get(backend_id)
        seed = st.backend.seed_cold_load_s if st else 0.0
        self.learner.record_load(backend_id, load_s, seed_cold_load_s=seed)
        log.info("backend %s: cold load observed %.1fs (prober-timed)",
                 backend_id, load_s)

    # ---------- /v1 ----------
    def _check_api_key(self, headers) -> bool:
        auth = headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            return False
        token = auth[7:].strip()
        # bytes, not str: hmac.compare_digest rejects non-ASCII str with
        # TypeError, so a single non-ASCII Bearer token (easy to send by
        # accident - any client that mis-decodes its key file) turned every
        # /v1 request into a 500 instead of a clean 401. Encoding both sides
        # keeps the constant-time compare and fails closed for wrong keys.
        tb = token.encode("utf-8", "surrogatepass")
        return any(hmac.compare_digest(tb, k.encode("utf-8", "surrogatepass"))
                   for k in self.config.settings.api_keys)

    async def v1_models(self, request):
        if not self._check_api_key(request.headers):
            return JSONResponse({"error": {"message": "invalid API key", "type": "authentication_error"}},
                                status_code=401)
        models = {}
        for st in self.states.values():
            b = st.backend
            if not b.enabled:
                continue
            for m in (st.client_models() or {"(unknown)": ""}):
                models.setdefault(m, {
                    "models": [], "tools": b.tools,
                    "vision": st.eff("vision"),
                    "max_context": st.eff("max_context"),
                    "idle_unload_s": st.eff("idle_unload_s"),
                    "reported_model": st.observed.get("model", ""),
                })
                models[m]["models"].append(b.id)
        data = []
        for m, v in models.items():
            meta = {"backends": v["models"], "tools": v["tools"],
                    "vision": v["vision"], "max_context": v["max_context"],
                    "idle_unload_s": v["idle_unload_s"]}
            if v["reported_model"]:
                meta["reported_model"] = v["reported_model"]
            data.append({"id": m, "object": "model", "owned_by": "waypoint",
                         "meta": meta})
        # aliases
        for alias in ("auto", "fast", "best"):
            data.append({"id": alias, "object": "model", "owned_by": "waypoint",
                         "meta": {"alias": True}})
        return JSONResponse({"object": "list", "data": data})

    async def v1_chat(self, request):
        if not self._check_api_key(request.headers):
            return JSONResponse({"error": {"message": "invalid API key", "type": "authentication_error"}},
                                status_code=401)
        try:
            body = _as_obj(await request.json())
            _check_chat_shape(body)
        except _BadBody as e:
            return JSONResponse({"error": {"message": str(e),
                                           "type": "invalid_request_error"}},
                                status_code=400)
        except Exception:  # noqa: BLE001
            return JSONResponse({"error": {"message": "invalid JSON body", "type": "invalid_request_error"}},
                                status_code=400)
        # Run chat() as its own task with a client-disconnect watcher. A
        # client that vanishes while QUEUED or pre-output is otherwise
        # invisible to the router: its job would dispatch later and generate
        # a full response for a dead client (zombie work - the 0.5.2
        # finding). Watching the ASGI receive channel for http.disconnect
        # lets us cancel chat() the moment the peer is gone, so the job is
        # torn down promptly (queue removal / slot free / upstream close)
        # instead of burning a slot on nobody. Once chat() returns, the
        # watcher is cancelled and StreamingResponse's own disconnect
        # listener takes over for the streaming phase (unchanged, tested).
        chat_task = asyncio.create_task(self.proxy.chat(body, request.headers))
        # `receive` is a starlette @property returning the raw ASGI receive
        # callable - do NOT call it here (that would invoke the callable and
        # orphan a coroutine). Calling it later inside the watcher is what
        # yields ASGI events (http.request / http.disconnect).
        receive = request.receive
        client_gone = False

        async def _watch_disconnect():
            nonlocal client_gone
            while True:
                try:
                    msg = await receive()
                except Exception:  # noqa: BLE001 - a broken watch must not
                    return            # kill a request that is still serving
                if msg.get("type") == "http.disconnect":
                    client_gone = True
                    chat_task.cancel()
                    return

        watcher = asyncio.create_task(_watch_disconnect())
        try:
            result = await chat_task
        except asyncio.CancelledError:
            watcher.cancel()
            if client_gone and chat_task.cancelled():
                # The client abandoned us mid-flight. Its bytes go nowhere
                # (uvicorn no-ops send() on a disconnected cycle); a
                # placeholder keeps the ASGI cycle clean rather than leaking
                # CancelledError into uvicorn's handler, which would log a
                # spurious error and attempt a 500.
                return JSONResponse({"error": {"message": "client disconnected",
                                               "type": "server_error"}},
                                    status_code=499)
            # A genuine external cancel (e.g. server shutdown): cancel the
            # child so no orphan outlives us, then restore today's
            # propagate-up semantics.
            chat_task.cancel()
            raise
        watcher.cancel()
        if result.stream is not None:
            from starlette.responses import StreamingResponse

            async def wrap():
                try:
                    async for chunk in result.stream:
                        yield chunk
                finally:
                    # The proxy generator's finally only runs when the
                    # generator is resumed or closed - a client disconnect
                    # cancels THIS task and would leave it suspended forever,
                    # holding the backend slot until the router's reaper
                    # sweeps it. Close it explicitly so the slot releases
                    # promptly (its teardown is cancellation-proof).
                    try:
                        await result.stream.aclose()
                    except Exception:  # noqa: BLE001 - teardown best-effort
                        pass
            headers = {"cache-control": "no-cache",
                       "x-accel-buffering": "no",
                       "x-waypoint-backend": result.backend_id}
            headers.update(result.extra_headers)   # e.g. Retry-After on a shed
            return StreamingResponse(wrap(), media_type="text/event-stream",
                                     headers=headers)
        headers = {"x-waypoint-backend": result.backend_id}
        headers.update(result.extra_headers)
        return Response(content=result.body, status_code=result.status_code,
                        media_type="application/json", headers=headers)

    async def status(self, _request):
        learned = self.learner.snapshot()
        return JSONResponse({
            "ok": True, "version": __version__, "time": time.time(),
            "backends": {bid: {"state": st.state.value, "latency_ms": st.last_latency_ms,
                               "active": len(st.active), "slots": st.eff("slots"),
                               "decode_tps": (learned.get(bid) or {}).get("decode_tps"),
                               "last_busy_s": (round(time.time() - st.last_busy, 1)
                                               if st.last_busy else None),
                               "failures": st.failures, "last_error": st.last_error,
                               "model": st.observed.get("model", ""),
                               "idle_unload_s": st.eff("idle_unload_s"),
                               "temp_c": st.temp_c,
                               "thermal_hold": st.thermal_hold,
                               "cpu_pct": st.cpu_pct,
                               "ram_used": st.ram_used,
                               "ram_total": st.ram_total,
                               "gpu_util": st.gpu_util,
                               "vram_used": st.vram_used,
                               "vram_total": st.vram_total,
                               "occ_busy": st.occ_busy,
                               "occ_state": st.occ_state,
                               "occ_seen": st.occ_seen,
                               # current-job progress for the dashboard's
                               # tile strip; None unless the engine reports
                               # active work and the reading is fresh
                               "occ_live": live_now(
                                   st, self.config.settings.occupancy_interval_s)}
                         for bid, st in self.states.items()},
            "queued": len(self.router.waiting),
            "decisions": self.router.decisions[-50:],
            "shed": self.router.shed_summary(),
        })

    async def view(self, _request):
        """Public read-only dashboard data: everything the page shows before
        anyone signs in. All key material is stripped; every mutation stays
        behind /admin/api (session + CSRF when login_required, open when
        not - settings.login_required rides along so the page can adapt).

        0.6.0 split: this endpoint is the LOGGED-OUT feed. It carries the
        same fields main did (settings, stats, queued, backend list) plus
        the aggregate window data (kpis, sparks, state-only events, the
        decision ring with its public stamps). Admin-only detail - backend
        URLs, config/stats events, the per-request observation ring - moved
        to GET /admin/api/dashboard, which follows the same policy: gated
        when login_required, open otherwise."""
        cfg = self.config
        return JSONResponse({
            "settings": self._settings_public(),
            "stats": self.learner.snapshot(),
            "queued": len(self.router.waiting),
            # public backend rows carry no URLs: an admin-only field now
            "backend_list": [
                {k: v for k, v in
                 _backend_dict(b, public=True, st=self.states.get(b.id)).items()
                 if k not in ("base_url", "health_url")}
                for b in cfg.backends],
            # 0.6.0 dashboard window data - all runtime-only, all secret-free:
            # KPI tiles over the last 5 min, per-backend decode sparklines
            # for the last hour, the STATE slice of the event ring (sleep /
            # wake / offline / online / enabled / disabled - operational
            # facts, public on main via /_status) and the decision ring with
            # its stamps (the routing tab filters/sorts client-side;
            # /_status keeps its minimal 50-row slice for liveness probes).
            "kpis": self.router.kpi_window(300.0),
            "sparks": self.router.decode_sparks(3600.0, 60),
            "events": [e for e in self.events.recent(100)
                       if e["kind"] == "state"],
            "decisions": self.router.decisions[-200:],
        })

    async def admin_dashboard(self, request):
        """Companion to /_view: the admin-only slice the dashboard merges in
        when it may show private detail (a session exists, or open mode).
        Read-only; the policy gate lives in admin_api() - 401 for logged-out
        callers when login_required, 403 on forged mutations without CSRF."""
        cfg = self.config
        return JSONResponse({
            "backend_list": [_backend_dict(b, public=False,
                                           st=self.states.get(b.id))
                             for b in cfg.backends],
            "events": self.events.recent(100),
            # terminal outcomes ride next to the decisions: the routing
            # table joins them by request id (per-request token counts and
            # decode windows - admin-only detail)
            "observations": list(self.router.observations)[-200:],
        })

    def _settings_public(self) -> dict:
        s = self.config.settings
        return {**s.__dict__,
                # never expose any part of a key publicly: a short key's first
                # six characters would be the whole key
                "api_keys": ["(hidden)"] if s.api_keys else [],
                "admin_password_hash": "(set)" if s.admin_password_hash else "(unset)"}

    # ---------- admin ----------
    async def admin_login(self, request):
        guard = await _admin_guard(request)
        if guard is not None:
            return guard
        try:
            body = _as_obj(await request.json())
        except _BadBody as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except ValueError:   # JSONDecodeError / UnicodeDecodeError both subclass it
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        pw = body.get("password", "")
        stored = self.config.settings.admin_password_hash
        if not stored or not verify_password(pw, stored):
            return JSONResponse({"error": "invalid password"}, status_code=401)
        token = secrets.token_urlsafe(24)
        self.sessions[token] = time.time() + SESSION_TTL_S
        resp = JSONResponse({"ok": True, "csrf": token})
        # max_age mirrors the server-side TTL so the cookie survives browser
        # restarts; activity slides both forward (see _admin_authed)
        resp.set_cookie("wp_session", token, httponly=True, samesite="lax",
                        path="/", max_age=SESSION_TTL_S)
        return resp

    async def admin_logout(self, request):
        """End this browser's session (other browsers stay signed in).
        SameSite=lax already blocks cross-site posts from carrying the cookie."""
        guard = await _admin_guard(request)
        if guard is not None:
            return guard
        token = request.cookies.get("wp_session", "")
        self.sessions.pop(token, None)
        resp = JSONResponse({"ok": True})
        resp.delete_cookie("wp_session", path="/")
        return resp

    def _admin_authed(self, request) -> bool:
        token = request.cookies.get("wp_session", "")
        exp = self.sessions.get(token)
        if not (exp and exp > time.time()):
            return False
        # sliding window: active use keeps the session alive; an idle week ends it
        self.sessions[token] = time.time() + SESSION_TTL_S
        # lazy sweep: sessions are only popped on logout, so browsers that
        # vanish (closed tab, dead cookie) leaked one entry each, forever.
        # Expired entries are already treated as absent, so dropping them
        # early changes nothing observable.
        if len(self.sessions) > 128:
            now = time.time()
            for tok in [t for t, e in self.sessions.items() if e <= now]:
                del self.sessions[tok]
        return True

    async def admin_api(self, request):
        guard = await _admin_guard(request)
        if guard is not None:
            return guard
        authed = self._admin_authed(request)
        # login_required (default off): false = the admin API is open, so an
        # unauthenticated caller may read AND edit. true = the pre-existing
        # rule: a session is required, and CSRF guards every mutation.
        # Without a session there is no cookie for a CSRF token to prove -
        # in open mode there is no auth to cross-site-request either, so the
        # check only applies to signed-in browsers (both modes).
        if not authed and self.config.settings.login_required:
            return JSONResponse({"error": "auth required"}, status_code=401)
        if authed and request.method in ("POST", "PATCH", "DELETE"):
            csrf = request.headers.get("x-csrf-token", "")
            # bytes on both sides: a non-ASCII header would otherwise raise
            # TypeError (500) instead of the intended 403 - same bug class
            # as the Bearer-key fix above.
            if not hmac.compare_digest(csrf.encode("utf-8", "surrogatepass"),
                                       request.cookies.get("wp_session", "")
                                       .encode("utf-8", "surrogatepass")):
                return JSONResponse({"error": "csrf token required"}, status_code=403)
        path = request.path_params.get("sub", "")
        try:
            return await self._admin_route(request, path)
        except _BadBody as e:   # valid JSON, wrong shape (not an object)
            return JSONResponse({"error": str(e)}, status_code=400)
        except ValueError:   # malformed JSON body from any admin JSON endpoint
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)

    async def _admin_route(self, request, path: str):
        cfg = self.config
        if path == "dashboard" and request.method == "GET":
            return await self.admin_dashboard(request)
        if path == "overview":
            return JSONResponse({
                "settings": self._settings_public(),
                "backends": {bid: {"state": st.state.value, "latency_ms": st.last_latency_ms,
                                   "failures": st.failures, "active": len(st.active),
                                   "last_error": st.last_error} for bid, st in self.states.items()},
                "stats": self.learner.snapshot(),
                "queued": len(self.router.waiting),
                "decisions": self.router.decisions[-50:],
            })
        if path == "backends" and request.method == "GET":
            # the direct key never echoes back (blank = "keep existing" in the
            # edit form); the env-var name is fine to show an authenticated admin
            return JSONResponse([_backend_dict(b, public=False,
                                               st=self.states.get(b.id))
                                 for b in cfg.backends])
        if path == "backends" and request.method == "POST":
            data = _as_obj(await request.json())
            try:
                # a null field (auto-toggled form field) takes the
                # constructor default, not None
                b = Backend(**{k: v for k, v in data.items()
                               if k in Backend.__dataclass_fields__ and v is not None})
            except (TypeError, ValueError) as e:   # ValueError = bad field type
                return JSONResponse({"error": str(e)}, status_code=400)
            # every field sent with a value is a deliberate manual pin; an
            # auto-toggled field arrives as null and stays on auto
            if any(existing.id == b.id for existing in cfg.backends):
                return JSONResponse({"error": f"backend id '{b.id}' exists"}, status_code=409)
            b._explicit = {k for k, v in data.items()
                           if k in Backend.__dataclass_fields__ and v is not None}
            cfg.backends.append(b)
            self.states[b.id] = self._new_state(b)
            self.prober.wake()   # probe the new backend now, not after a slow deadline
            self.discoverer.wake()
            cfg.save(self._config_path)
            self.events.add("config", f"backend added: {b.id}", backend=b.id)
            return JSONResponse({"ok": True, "id": b.id})
        if path.startswith("backends/") and request.method in ("PATCH", "DELETE"):
            bid = path.split("/", 1)[1]
            b = cfg.backend(bid)
            if not b:
                return JSONResponse({"error": "not found"}, status_code=404)
            if request.method == "DELETE":
                cfg.backends.remove(b)
                self.states.pop(bid, None)
                self.learner.reset(bid)   # no orphan learned stats for a removed machine
                self.detected.purge(bid)  # ...or detected facts
                self.prober.wake()   # rescan deadlines without the removed backend
                self.discoverer.wake()
            else:
                data = _as_obj(await request.json())
                if "id" in data and data["id"] != b.id:
                    return JSONResponse(
                        {"error": "backend id cannot be changed (delete and re-add)"},
                        status_code=400)
                changed_fields: set = set()
                # validate EVERY value before applying any: a half-applied
                # PATCH would leave memory diverged from the saved file
                try:
                    coerced = {}
                    for k, v in data.items():
                        if k in Backend.__dataclass_fields__ and v is not None:
                            coerced[k] = _coerce_field(b, k, v)
                    # the door rule Backend.__post_init__ enforces at load
                    # time, cross-checked here: resume at/above disable
                    # leaves no hysteresis gap (oscillation, or a hold that
                    # engages and releases on one reading). PATCH mutates in
                    # place, so the constructor never re-runs.
                    if (coerced.get("thermal_resume_c", b.thermal_resume_c)
                            >= coerced.get("thermal_disable_c", b.thermal_disable_c)):
                        raise ValueError(
                            "thermal_resume_c must be below thermal_disable_c")
                except ValueError as e:
                    return JSONResponse({"error": str(e)}, status_code=400)
                for k, v in data.items():
                    if k not in Backend.__dataclass_fields__:
                        continue
                    if k in AUTO_FIELDS:
                        # a value pins the field (manual); null resets it to
                        # auto - detection may fill it again
                        if v is None:
                            b.reset_auto(k)
                        else:
                            b.set_manual(k, v)
                    elif v is not None:
                        b.set_manual(k, v)   # manual-only field: remember the pin
                    if k in Backend.__dataclass_fields__ and k != "id":
                        changed_fields.add(k)
                # guard off => nothing is enforced (0.6.8): release a hold
                # from an earlier guard-on period instead of stranding the
                # box out of routing until someone re-enables the guard
                st = self.states.get(bid)
                if st is not None and not b.thermal_guard and st.thermal_hold:
                    st.thermal_hold = False
                    log.info("thermal hold released on '%s': guard switched off", bid)
            cfg.save(self._config_path)
            self.discoverer.wake()
            # events table feed (0.6.0): FIELD NAMES only - a value could
            # be an api_key or any other secret the form carries.
            if request.method == "DELETE":
                self.events.add("config", f"backend deleted: {bid}", backend=bid)
            else:
                self.events.add(
                    "config",
                    f"backend edited: {bid} "
                    f"({', '.join(sorted(changed_fields)) or 'no fields changed'})",
                    backend=bid)
            return JSONResponse({"ok": True})
        if path == "settings" and request.method == "PATCH":
            data = _as_obj(await request.json())
            # same contract as the backend PATCH above: coerce EVERY value
            # first, apply only if the whole body is valid. A 400 mid-loop
            # would leave earlier keys mutated in memory while the saved file
            # keeps the old ones - and the next unrelated save (password
            # change, backend edit) would persist the half-applied body.
            staged: dict = {}
            try:
                for k, v in data.items():
                    if k in ("best_order", "default_model", "shadow_strategies"):
                        staged[k] = _coerce_field(cfg.settings, k, v)
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            for k, v in staged.items():
                setattr(cfg.settings, k, v)
            cfg.save(self._config_path)
            self.events.add(
                "config",
                f"settings changed ({', '.join(sorted(staged)) or 'no fields'})")
            return JSONResponse({"ok": True})
        if path == "password" and request.method == "POST":
            data = _as_obj(await request.json())
            new_pw = data.get("new_password", "")
            cur_pw = data.get("current_password", "")
            if not isinstance(new_pw, str):
                return JSONResponse({"error": "new_password must be a string"},
                                    status_code=400)
            if len(new_pw) < MIN_PASSWORD_LEN:
                return JSONResponse(
                    {"error": f"new password must be at least {MIN_PASSWORD_LEN} characters"},
                    status_code=400)
            stored = cfg.settings.admin_password_hash
            if stored and not verify_password(cur_pw, stored):
                return JSONResponse({"error": "current password is wrong"}, status_code=400)
            cfg.settings.admin_password_hash = hash_password(new_pw)
            cfg.save(self._config_path)
            # every OTHER session is signed out; this browser stays logged in
            my_token = request.cookies.get("wp_session", "")
            for tok in [t for t, exp in self.sessions.items() if t != my_token]:
                del self.sessions[tok]
            log.info("admin password changed via dashboard")
            return JSONResponse({"ok": True})
        if path == "stats/reset" and request.method == "POST":
            n = self.learner.reset_all()
            log.info("admin reset learned stats for all backends (%d rows)", n)
            self.events.add("stats", f"learned stats reset for all backends ({n} rows)")
            return JSONResponse({"ok": True, "reset": n})
        if path.startswith("stats/") and request.method == "DELETE":
            # the backend may no longer be in config (machine removed before
            # purge-on-delete existed): drop learned rows regardless
            bid = path.split("/", 1)[1]
            self.events.add("stats", f"learned stats reset: {bid}", backend=bid)
            return JSONResponse({"ok": True, "had_stats": self.learner.reset(bid)})
        if path == "test-connection" and request.method == "POST":
            return await self._test_connection(request)
        return JSONResponse({"error": "unknown admin route"}, status_code=404)

    async def _test_connection(self, request):
        """Admin-only "Test connection" for the backend add/edit dialog
        (0.6.0; key check 0.6.12): one GET of the engine's /health, then -
        only if that answered - one GET of the engine's model list with the
        configured key. /health stays open on keyed engines (the live fleet's
        exact behavior), so reachability alone reported a box with a wrong
        key as fine while every routed request got a 401. Short timeout, NO
        state change - the prober keeps owning all routing-relevant state.
        Auth + CSRF are enforced by the admin_api wrapper. An admin who can
        reach this endpoint can already point the prober at any URL by
        adding a backend, so this adds no new reach; the scheme check just
        keeps a typo from burning the timeout on a non-HTTP URL. The key is
        sent only to the engine's own base URL and httpx does not follow
        redirects, so a hostile redirect cannot leak it elsewhere (same
        reasoning as discovery)."""
        data = _as_obj(await request.json())
        base_url = data.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            return JSONResponse({"error": "base_url is required"}, status_code=400)
        health_url = data.get("health_url")
        # same derivation the prober uses (Backend.effective_health_url):
        # an explicit health_url wins, else strip a trailing /v1 and append
        # /health at the host root.
        try:
            b = Backend(id="_test_connection", name="_test_connection",
                        base_url=base_url.strip(),
                        health_url=(health_url.strip()
                                    if isinstance(health_url, str)
                                    and health_url.strip() else ""))
            url = b.effective_health_url()
        except (TypeError, ValueError) as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return JSONResponse({"error": "base_url must be an http(s) URL"},
                                status_code=400)
        # key resolution: a typed key wins (test a new key before saving);
        # a blank field means "keep existing", so fall back to the stored
        # backend's key (direct or via its env var) when the caller names
        # one. No key at all -> probe unauthenticated on purpose: an open
        # engine must pass, a keyed one must flag.
        key = ""
        typed = data.get("api_key")
        if isinstance(typed, str) and typed.strip():
            key = typed.strip()
        else:
            bid = data.get("backend_id")
            if isinstance(bid, str) and bid:
                stored = self.config.backend(bid)
                if stored:
                    key = stored.resolved_key()
        skipped = {"checked": False, "ok": None, "key_sent": bool(key),
                   "status_code": None, "detail": "skipped"}
        t0 = time.time()
        try:
            # trust_env=False: LAN-direct like every other outbound client
            # here (prober, proxy, thermal) - never via ambient proxies
            async with httpx.AsyncClient(timeout=3.0, follow_redirects=False,
                                         trust_env=False) as client:
                resp = await client.get(url)
                out = {"ok": resp.is_success,
                       "status_code": resp.status_code,
                       "latency_ms": round((time.time() - t0) * 1000),
                       "detail": f"HTTP {resp.status_code}",
                       "auth": dict(skipped)}
                if not resp.is_success:
                    return JSONResponse(out)
                # key check: the same endpoint discovery trusts (OpenAI
                # standard /v1/models), same Bearer header. 401/403 = the
                # key is rejected; anything else (404, mid-load 503, junk
                # body) is inconclusive, not a failure.
                headers = {"Authorization": f"Bearer {key}"} if key else {}
                try:
                    m = await client.get(
                        base_url.strip().rstrip("/") + "/models",
                        headers=headers)
                except (httpx.HTTPError, OSError):
                    # health already answered; a blip on the second probe
                    # is inconclusive, not "unreachable"
                    out["auth"] = {"checked": True, "ok": None,
                                   "key_sent": bool(key),
                                   "status_code": None,
                                   "detail": "probe failed"}
                    return JSONResponse(out)
                if m.is_success:
                    a_ok = True
                elif m.status_code in (401, 403):
                    a_ok = False
                else:
                    a_ok = None
                out["auth"] = {"checked": True, "ok": a_ok,
                               "key_sent": bool(key),
                               "status_code": m.status_code,
                               "detail": f"HTTP {m.status_code}"}
                return JSONResponse(out)
        except (httpx.HTTPError, OSError, httpx.InvalidURL) as e:
            # InvalidURL is a ValueError subclass, not HTTPError: a typo'd
            # port in the form field must answer ok=false, never a 500
            return JSONResponse({"ok": False, "status_code": None,
                                 "latency_ms": round((time.time() - t0) * 1000),
                                 "detail": f"{type(e).__name__}: {e}",
                                 "auth": dict(skipped)})

    async def dashboard(self, _request):
        idx = os.path.join(DASHBOARD_DIR, "index.html")
        if os.path.exists(idx):
            with open(idx, encoding="utf-8") as f:
                # no-cache: the dashboard is an operator tool - a stale
                # cached copy after a deploy shows old stats/decisions and
                # wastes debugging time. Same rationale as the SSE stream
                # header above. HTML only: API routes keep their caching
                # semantics (and auth) untouched.
                return Response(f.read(), media_type="text/html",
                                headers={"cache-control": "no-cache"})
        return PlainTextResponse("dashboard not built yet", status_code=404)

    def _build_app(self) -> Starlette:
        routes = [
            Route("/v1/models", self.v1_models),
            Route("/v1/chat/completions", self.v1_chat, methods=["POST"]),
            # Bare-path compat (0.4.1): clients that configure the baseURL
            # WITHOUT the /v1 suffix used to hit Starlette's default 404
            # ("The model couldn't respond") on every request. Same handlers,
            # so auth and semantics are identical - the /v1 prefix is
            # optional, never a second behaviour.
            Route("/models", self.v1_models),
            Route("/chat/completions", self.v1_chat, methods=["POST"]),
            Route("/_status", self.status),
            Route("/_view", self.view),
            Route("/admin/login", self.admin_login, methods=["POST"]),
            Route("/admin/logout", self.admin_logout, methods=["POST"]),
            Route("/admin/api/{sub:path}", self.admin_api,
                  methods=["GET", "POST", "PATCH", "DELETE"]),
            Route("/", self.dashboard),
        ]
        if os.path.isdir(DASHBOARD_DIR):
            routes.append(Mount("/static", StaticFiles(directory=DASHBOARD_DIR)))

        @asynccontextmanager
        async def lifespan(_app):
            await self._startup()
            yield
            await self._shutdown()

        return Starlette(routes=routes, lifespan=lifespan)

    async def _startup(self):
        self._config_path = getattr(self, "_config_path", "config.json")
        self.prober.start()
        self.discoverer.start()
        self.thermal.start()
        self.occupancy.start()
        log.info("waypoint up: %d backends, port %d", len(self.config.backends),
                 self.config.settings.listen_port)

    async def _shutdown(self):
        await self.discoverer.stop()
        await self.prober.stop()
        await self.thermal.stop()
        await self.occupancy.stop()
        await self.proxy.aclose()
        self.detected.close()
        self.learner.close()


def create_app(config: Config, db_path: str = "waypoint.db", config_path: str = "config.json") -> Starlette:
    app = App(config, db_path)
    app._config_path = config_path
    return app.app


def run(config_path: str, db_path: str = "waypoint.db", host: str | None = None, port: int | None = None):
    import uvicorn
    cfg = Config.load(config_path)
    # deployment surface (compose) wins over the file for the login policy;
    # a typo'd WP_LOGIN_REQUIRED refuses to start rather than guess
    note = cfg.apply_env_overrides()
    if note:
        log.info(note)
    app = create_app(cfg, db_path, config_path)
    uvicorn.run(app, host=host or cfg.settings.listen_host,
                port=port or cfg.settings.listen_port, log_level="info")