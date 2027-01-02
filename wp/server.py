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
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import fields
from urllib.parse import urlparse

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from . import __version__
from .backends import BackendState, Prober
from .bench import (SeedBench, marker_path_for, remove_intent_marker)
from .config import (AUTO_FIELDS, Backend, Config, SETTINGS_DENY, Settings,
                     _coerce_field, normalize_shadow_strategies,
                     settings_ui_schema)
from .discovery import Detected, Discoverer, FamilyWatch
from .engines import PROFILES as ENGINE_PROFILES, profile, resolved_family
from .events import EventLog
from .occupancy import OccupancyMonitor, live_now, parked_now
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


def _backend_dict(b: Backend, public: bool, st: BackendState | None = None,
                  occ_interval: float = 0.0) -> dict:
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
    # wins; then the engine's own /health service string; then fingerprint
    # discovery. Display-only - routing never reads it. Resolution lives in
    # engines.resolved_family so the bench cold phase and the badge never
    # drift (0.8.17).
    fam = resolved_family(b, st.observed if st is not None else None,
                          st.detected if st is not None else None)
    d["family"] = fam
    d["family_label"] = (ENGINE_PROFILES[fam].label
                         if fam in ENGINE_PROFILES else fam)
    # cold-load capability (0.8.17): the family's engine profile carries a
    # verified cold control route (bench cold phase). Display-only fact the
    # dashboard tickbox gates on; unknown pins fall back to generic = no.
    d["cold_control"] = profile(fam).cold is not None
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
        # PCIe link facts (0.8.13): generation ceiling + lane width of the
        # slowest card, RX/TX summed; per-card detail rides in gpus.
        d["pcie_gen_max"] = st.pcie_gen_max
        d["pcie_width"] = st.pcie_width
        d["pcie_rx_mb"] = st.pcie_rx_mb
        d["pcie_tx_mb"] = st.pcie_tx_mb
        # engine-reported occupancy (opt-in poll): last reading, raw engine
        # state string, when it was read (age), and the recent-job duration
        # median the router prices invisible work with. The router acts on
        # it through occupancy.busy_now() (age-gated); the dashboard shows
        # the raw picture.
        d["occ_busy"] = st.occ_busy
        d["occ_state"] = st.occ_state
        d["occ_seen"] = st.occ_seen
        d["occ_median_s"] = st.occ_median_s
        # parked flag (0.8.17): the engine says "asleep" (loaded, VRAM
        # free, wakes on request). Display-only - the card chip uses it.
        d["asleep_now"] = parked_now(st, occ_interval)
    return d


# ---------- key/URL tie rule + editor redaction (0.8.6) ----------

# The config editor's GET swaps stored key material for this placeholder; a
# save that still carries it restores the stored value (backend keys by id,
# client keys as a whole list). The placeholder never reaches the file.
KEY_PLACEHOLDER = "***REDACTED***"


def _key_fingerprint(key: str) -> str:
    """Stable identity for a stored client key: the first 8 hex chars of its
    sha256. Per-key removal addresses keys by this, never by list position -
    a position shifts when an entry above it is removed, so a stale UI or a
    second tab could delete the WRONG key. The fingerprint is the identity
    half of a write-only contract: it identifies a key without revealing it
    (the plaintext never rides any response). Tradeoff: an admin-read caller
    learns sha256 prefixes and could offline-crack a WEAK key - client keys
    should be long random tokens."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def _norm_url(u) -> str:
    """Comparison form for 'did the URL change': trimmed, trailing slashes
    gone. 'http://gpu-box-1:8080/v1' and the same URL with a stray '/' are
    the same place as far as carrying a key goes."""
    return u.strip().rstrip("/") if isinstance(u, str) else ""


def _key_url_tie_error(live: Backend, new: dict, confirmed: bool,
                       authed: bool) -> str | None:
    """The key/URL tie rule (0.8.6): a stored key must not ride an edit to a
    different URL without a fresh declaration or an authenticated confirm.

    `live` is the stored backend; `new` carries the POST-EDIT value of every
    field the rule reads (base_url, temp_url, api_key, api_key_env) - the
    caller resolves "absent" per its own semantics (PATCH: absent keeps the
    stored value; the editor: absent is the dataclass default). Returns None
    when the edit is fine, else the error message.

    A fresh declaration is a literal key different from the stored one, or an
    env-var NAME different from the stored one - the dashboard form always
    submits the stored env name, so an unchanged name is not a declaration.
    `confirmed` skips the check entirely; callers must AND the request's
    confirm flag with a valid session, so an open-mode caller without one
    cannot move a stored key at all."""
    changed = []
    if _norm_url(new["base_url"]) != _norm_url(live.base_url):
        changed.append("base_url")
    if _norm_url(new["temp_url"]) != _norm_url(live.temp_url):
        changed.append("temp_url")
    if not changed:
        return None                          # same URL: no key moves
    if confirmed:
        return None
    lit = new["api_key"] if isinstance(new["api_key"], str) else ""
    env = new["api_key_env"] if isinstance(new["api_key_env"], str) else ""
    # key still resolves after the edit? nothing to move -> fine
    if not (lit.strip() or (env.strip() and os.environ.get(env.strip(), ""))):
        return None
    # fresh declaration? a different literal typed, or a different env name
    if lit.strip() and lit.strip() != (live.api_key or "").strip():
        return None
    if env.strip() and env.strip() != (live.api_key_env or "").strip():
        return None
    msg = (f"{' and '.join(changed)} changed - the stored key would be sent "
           f"to the new URL without a fresh declaration")
    if authed:
        return (msg + ". Confirm to send it anyway, or type a new key or "
                "clear the key")
    # no session: the confirm flag is deliberately ignored, so point at the
    # ways out (an env-keyed backend has no literal to retype - say so)
    return (msg + ". Sign in to confirm, or type a new key or clear the key"
            + ("; for an env-var key, sign in or edit config.json on disk"
               if env.strip() and not lit.strip() else ""))


def _redact_config_text(text: str) -> str:
    """Editor GET (0.8.6): the raw file view must not carry key material.
    Backend api_key literals -> KEY_PLACEHOLDER (a save restores them by
    id); settings.api_keys -> the placeholder as the list's ONLY entry (a
    save restores the whole stored list - list positions cannot identify
    individual keys). Text with nothing to redact is returned untouched, so
    the common keyless round-trip keeps the file's formatting. A malformed
    file cannot be parsed: best-effort regex pass so a key on a canonical
    "api_key": "..." line still never reaches the browser."""
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        changed = False
        b_raw = parsed.get("backends")
        if isinstance(b_raw, list):
            for entry in b_raw:
                if (isinstance(entry, dict)
                        and isinstance(entry.get("api_key"), str)
                        and entry["api_key"].strip()):
                    entry["api_key"] = KEY_PLACEHOLDER
                    changed = True
        s_raw = parsed.get("settings")
        if isinstance(s_raw, dict):
            keys = s_raw.get("api_keys")
            if (isinstance(keys, list)
                    and any(isinstance(k, str) and k.strip() for k in keys)):
                s_raw["api_keys"] = [KEY_PLACEHOLDER]
                changed = True
        return json.dumps(parsed, indent=2) if changed else text
    # malformed JSON: best effort only - exotic placements inside a broken
    # file cannot be found without a parse (documented gap)
    text = re.sub(r'("api_key"\s*:\s*")[^"]*(")',
                  lambda m: m.group(1) + KEY_PLACEHOLDER + m.group(2), text)
    text = re.sub(r'("api_keys"\s*:\s*)\[[^\]]*\]',
                  lambda m: m.group(1) + '["' + KEY_PLACEHOLDER + '"]', text)
    return text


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
        # slow metadata poller (/props, /v1/models); interval 0 disables it.
        # The family watch is App-owned so the purge sites can forget()
        # removed ids; the callback reads learner/events/config at CALL
        # time - all exist before the first poll can fire.
        self.family_watch = FamilyWatch()
        self.discoverer = Discoverer(self.states, self.detected,
                                     interval=config.settings.discover_interval_s,
                                     timeout=config.settings.probe_timeout_s,
                                     family_watch=self.family_watch,
                                     on_family_change=self._on_family_change)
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
        # the learner warns about seed divergence through this ring (fleet
        # audit 2027-01-01) and takes its threshold from Settings - the
        # value is pushed again on every hot-reload
        self.learner.events = self.events
        self.learner.seed_divergence_ratio = \
            config.settings.seed_divergence_ratio
        # seed benchmark (0.8.11): on-demand admin tool - disables one
        # backend, measures raw decode/prefill speed against the engine and
        # writes the config seeds. One run at a time, gateway-wide. The
        # intent marker (interruption safety) lives next to the config
        # file; _config_path is set before the first run.
        self.bench = SeedBench(
            config, self.states, self.events, self._save_config,
            marker_path=lambda: marker_path_for(
                getattr(self, "_config_path", "config.json")),
            learner=self.learner)
        # Hot config reload (0.8.0): content-polling watcher task.
        # _file_bytes tracks the file as the gateway last saw it - a save
        # the gateway made itself is byte-identical, so it never
        # re-triggers a reload (see _save_config / _write_config).
        self._file_bytes: bytes | None = None
        self._cfg_stop = asyncio.Event()
        self._watch_task: asyncio.Task | None = None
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

    def _on_cold_load(self, backend_id: str, load_s: float,
                      model: str = "") -> None:
        """Prober timed an idle->loaded wake it did not dispatch itself
        (external client, scheduler, manual use): feed it to the learner.
        model = the wire id the engine now reports resident ("": engine
        does not name it); the learner attributes the sample per-model
        when it has one (0.8.3)."""
        st = self.states.get(backend_id)
        seed = st.backend.seed_cold_load_s if st else 0.0
        self.learner.record_load(backend_id, load_s, seed_cold_load_s=seed,
                                 model=model)
        log.info("backend %s: cold load observed %.1fs (prober-timed)%s",
                 backend_id, load_s, f" model={model}" if model else "")

    def _on_family_change(self, backend_id: str, old: str, new: str) -> None:
        """Discovery confirmed the engine behind a backend changed family
        (FAMILY_FLIP_POLLS consecutive polls - fleet audit 2027-01-01).
        The learned rates still describe the OLD engine: reset them so the
        next samples price the new one honestly. The event fires in BOTH
        knob states - "don't touch my stats" is not "don't tell me" - and
        manual seed config is never touched. Family stays display-only
        for routing; this is pricing fidelity only."""
        log.info("backend %s: engine family changed %s -> %s",
                 backend_id, old, new)
        if not self.config.settings.auto_reset_on_engine_change:
            self.events.add("stats",
                            f"engine family changed {old} -> {new}; learned "
                            f"stats kept (auto-reset off)",
                            backend=backend_id, frm=old, to=new)
            return
        pre = self.learner.snapshot().get(backend_id, {})
        had = self.learner.reset(backend_id)
        if had and pre:
            detail = (f" (pre-reset: prefill {pre.get('prefill_tps')} tok/s, "
                      f"decode {pre.get('decode_tps')} tok/s, cold "
                      f"{pre.get('cold_load_s')} s, "
                      f"{pre.get('n_samples')} samples)")
        elif not had:
            detail = " (nothing learned yet)"
        else:
            detail = ""
        self.events.add("stats",
                        f"engine family changed {old} -> {new}; learned "
                        f"stats reset{detail}",
                        backend=backend_id, frm=old, to=new)

    # ---------- hot config reload (0.8.0) ----------

    def _save_config(self) -> None:
        """Config.save + byte-tracking: the watcher must not re-apply what
        the gateway just wrote (file content == tracked bytes -> no-op)."""
        text = self.config.save(self._config_path)
        self._file_bytes = text.encode("utf-8")

    def _write_config(self, text: str) -> None:
        """Atomic raw-text write + byte-tracking (same no-op guarantee as
        _save_config; the editor sends the file's exact text back)."""
        tmp = self._config_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, self._config_path)
        self._file_bytes = text.encode("utf-8")

    def _start_config_watch(self) -> None:
        if self.config.settings.config_watch_s <= 0:
            return                          # watch off: restart to apply
        if self._watch_task is not None and not self._watch_task.done():
            return                          # already polling
        self._cfg_stop.clear()
        self._watch_task = asyncio.create_task(self._config_watch_loop())

    def _stop_config_watch(self) -> None:
        self._cfg_stop.set()                # the loop exits at its next wait

    async def _config_watch_loop(self) -> None:
        """Poll config.json on the configured cadence. The cadence itself is
        read live every cycle, so editing config_watch_s applies too (0
        stops the loop; the editor path can restart it via _apply_config)."""
        while not self._cfg_stop.is_set():
            interval = self.config.settings.config_watch_s
            if interval <= 0:
                return
            try:
                await asyncio.wait_for(self._cfg_stop.wait(),
                                       timeout=interval)
                return                      # shutdown
            except asyncio.TimeoutError:
                pass
            await self._reload_config_file()

    async def _reload_config_file(self) -> str | None:
        """Re-read config.json and apply what changed. Returns the change
        summary, "" = valid file with nothing changed, None = nothing
        applied. The new content is claimed BEFORE parsing, so one bad
        file warns once instead of every poll."""
        try:
            with open(self._config_path, "rb") as f:
                raw = f.read()
        except OSError as e:
            log.warning("config watch: cannot read %s: %s",
                        self._config_path, e)
            return None
        if raw == self._file_bytes:
            return None
        self._file_bytes = raw
        try:
            # utf-8-sig: a hand-edited file may carry a Windows BOM
            new_cfg = Config.from_dict(json.loads(raw.decode("utf-8-sig")))
        except ValueError as e:
            # JSONDecodeError and UnicodeDecodeError are ValueError subclasses
            log.warning("config watch: %s not applied: %s",
                        self._config_path, e)
            return None
        note = new_cfg.apply_env_overrides()
        if note:
            log.info("config watch: %s", note)
        return self._announce(await self._apply_config(new_cfg),
                              "config reloaded")
    async def _apply_config(self, new_cfg: Config) -> str:
        """Diff new_cfg against the live config and apply it IN PLACE (the
        Settings dataclass is shared by reference - Router, Proxy and the
        pollers read it live). Knobs copied into components at construction
        are refreshed through their reconfigure()/attribute paths. Backend
        add/remove/edit mirrors the dashboard routes. Returns a human
        summary; "" = nothing changed."""
        cur = self.config
        s = cur.settings
        old_listen = (s.listen_host, s.listen_port)
        changed_settings: list[str] = []
        for f in fields(Settings):
            old, new = getattr(s, f.name), getattr(new_cfg.settings, f.name)
            if old != new:
                changed_settings.append(f.name)
                setattr(s, f.name, new)

        # component knobs: refresh every one - cheap and idempotent, and a
        # settings diff may have changed any of them
        await self._apply_settings_knobs()

        # backends: the file is the source of truth. Kept ids swap their
        # Backend reference (runtime state - probe state, failures,
        # in-flight handles, detected facts - lives on the BackendState,
        # never on the Backend). Added/removed mirror the admin routes.
        old_by_id = {b.id: b for b in cur.backends}
        new_by_id = {b.id: b for b in new_cfg.backends}
        added = [bid for bid in new_by_id if bid not in old_by_id]
        removed = [bid for bid in old_by_id if bid not in new_by_id]
        edited: list[tuple[str, list[str]]] = []
        for bid, nb in new_by_id.items():
            ob = old_by_id.get(bid)
            if ob is None:
                continue
            diff = sorted(f.name for f in fields(Backend)
                          if getattr(ob, f.name) != getattr(nb, f.name))
            if diff:
                edited.append((bid, diff))
                if "seed_prefill_tps" in diff or "seed_cold_load_s" in diff:
                    # same re-evaluation as the admin PATCH door: a
                    # hot-reloaded seed edit must clear or keep the
                    # divergence latches without waiting for an
                    # observation the box may never generate
                    self.learner.reseed(bid, nb.seed_prefill_tps,
                                        nb.seed_cold_load_s)
            st = self.states.get(bid)
            if st is not None:
                st.backend = nb
        for bid in removed:
            self.states.pop(bid, None)
            self.learner.reset(bid)      # no orphan learned stats
            self.detected.purge(bid)     # ...or detected facts
            self.family_watch.forget(bid)  # ...or family-watch state
        cur.backends[:] = new_cfg.backends
        for bid in added:
            self.states[bid] = self._new_state(new_by_id[bid])
        if added or removed:
            self.prober.wake()           # probe/rescan the new fleet now
            self.discoverer.wake()
        elif edited:
            self.discoverer.wake()

        # ---- summary ----
        parts: list[str] = []
        if changed_settings:
            parts.append("settings changed ("
                         + ", ".join(sorted(changed_settings)) + ")")
        if added:
            parts.append("backend added: " + ", ".join(sorted(added)))
        if removed:
            parts.append("backend deleted: " + ", ".join(sorted(removed)))
        for bid, diff in sorted(edited):
            parts.append(f"backend edited: {bid} ({', '.join(diff)})")
        if (s.listen_host, s.listen_port) != old_listen:
            parts.append("listen address changed - restart to rebind")
        return "; ".join(parts)

    async def _apply_settings_knobs(self) -> None:
        """Refresh the knobs that components copied from Settings at
        construction, and match the config watcher's cadence to the live
        value. Cheap and idempotent: every path that mutates Settings -
        the hot-reload diff above, the dashboard settings PATCH - runs
        this once the values have landed, so a bare setattr can never
        leave a component serving a stale knob."""
        s = self.config.settings
        self.prober.reconfigure(interval=s.probe_interval_s,
                                timeout=s.probe_timeout_s,
                                strikes=s.probe_fail_strikes,
                                idle_interval=s.probe_idle_interval_s)
        await self.discoverer.reconfigure(interval=s.discover_interval_s,
                                          timeout=s.probe_timeout_s)
        await self.thermal.reconfigure(interval=s.thermal_interval_s)
        await self.occupancy.reconfigure(interval=s.occupancy_interval_s)
        r = self.router
        r.max_queue_wait = s.queue_max_wait_s
        r.queue_deadline_margin = s.queue_deadline_margin
        r.queue_ceiling_s = s.queue_ceiling_s
        r.stall_limit_s = s.queue_stall_limit_s
        r.divert_wait_s = s.divert_wait_s
        r.divert_slop = s.divert_slop
        # the divergence knob lives on the learner (it is read inside the
        # record paths, which Settings never reaches from there)
        self.learner.seed_divergence_ratio = s.seed_divergence_ratio
        self.proxy.client.timeout = httpx.Timeout(s.request_timeout_s,
                                                  connect=5.0)
        # the watch knob itself may have changed: match the poller to it
        if s.config_watch_s > 0:
            self._start_config_watch()
        else:
            self._stop_config_watch()

    def _announce(self, summary: str, prefix: str) -> str | None:
        """One log line + one event-ring row per applied change."""
        if not summary:
            return None
        log.info("%s: %s", prefix, summary)
        self.events.add("config", summary)
        return summary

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
                               "pcie_gen_max": st.pcie_gen_max,
                               "pcie_width": st.pcie_width,
                               "pcie_rx_mb": st.pcie_rx_mb,
                               "pcie_tx_mb": st.pcie_tx_mb,
                               "occ_busy": st.occ_busy,
                               "occ_state": st.occ_state,
                               "occ_seen": st.occ_seen,
                               # parked flag (0.8.17): engine-reported
                               # "asleep" (loaded, VRAM free, wakes on
                               # request); the card chip shows Asleep.
                               # Display-only; age-gated like the rest.
                               "asleep_now": parked_now(
                                   st, self.config.settings.occupancy_interval_s),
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
                 _backend_dict(b, public=True, st=self.states.get(b.id),
                               occ_interval=self.config.settings.occupancy_interval_s).items()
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
            # shadow comparison rollup (0.8.15): per-policy agreement counts
            # since start. Aggregate counters + backend ids only - both are
            # already public here, no secrets ride along.
            "shadow": self.router.shadow_summary(),
        })

    async def admin_dashboard(self, request):
        """Companion to /_view: the admin-only slice the dashboard merges in
        when it may show private detail (a session exists, or open mode).
        Read-only; the policy gate lives in admin_api() - 401 for logged-out
        callers when login_required, 403 on forged mutations without CSRF."""
        cfg = self.config
        return JSONResponse({
            "backend_list": [_backend_dict(b, public=False,
                                           st=self.states.get(b.id),
                                           occ_interval=self.config.settings.occupancy_interval_s)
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
                                               st=self.states.get(b.id),
                                               occ_interval=self.config.settings.occupancy_interval_s)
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
            self._save_config()
            self.events.add("config", f"backend added: {b.id}", backend=b.id)
            return JSONResponse({"ok": True, "id": b.id})
        if (path.startswith("backends/") and request.method in ("GET", "POST")
                and len(path.split("/")) == 3 and path.split("/")[2] == "benchmark"):
            # seed benchmark (0.8.11): POST starts a run (409 while one is
            # in flight), GET polls its status. Admin-gated + CSRF like the
            # rest of this API; the run itself lives in wp/bench.py.
            bid = path.split("/")[1]
            if not cfg.backend(bid):
                return JSONResponse({"error": "not found"}, status_code=404)
            if request.method == "GET":
                return JSONResponse(self.bench.status(bid))
            # the opt-in cold phase flag (0.8.17): a bodyless POST keeps the
            # pre-0.8.17 behaviour (warm measurement only); a present body
            # must be a JSON object - malformed lands as 400 via the
            # boundary handlers, non-object via _as_obj.
            raw = await request.body()
            body = _as_obj(json.loads(raw)) if raw else {}
            cold = body.get("cold", False) is True
            # start() is the check-and-claim: False means another run owns
            # the gateway (covers the check-then-start race too)
            if not self.bench.start(bid, cold=cold):
                return JSONResponse({"error": "a benchmark is already running"},
                                    status_code=409)
            self.events.add("bench", "seed benchmark started", backend=bid)
            return JSONResponse({"ok": True, **self.bench.status(bid)})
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
                self.family_watch.forget(bid)  # ...or family-watch state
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
                # key/URL tie rule (0.8.6), validated BEFORE anything is
                # applied (same contract as the coercion above). "Absent"
                # keeps the stored value - PATCH semantics. The confirm flag
                # only counts with a valid session (the wrapper has already
                # enforced CSRF for authenticated mutations): an open-mode
                # caller without one cannot move a stored key.
                authed = self._admin_authed(request)
                tie = _key_url_tie_error(
                    b,
                    {"base_url": coerced.get("base_url", b.base_url),
                     "temp_url": coerced.get("temp_url", b.temp_url),
                     "api_key": coerced.get("api_key", b.api_key),
                     "api_key_env": coerced.get("api_key_env", b.api_key_env)},
                    confirmed=data.get("confirm_key_source") is True and authed,
                    authed=authed)
                if tie:
                    return JSONResponse(
                        {"error": tie,
                         "code": "key_source_confirmation_required"},
                        status_code=400)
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
                if changed_fields & {"seed_prefill_tps", "seed_cold_load_s"}:
                    # seeds changed on an observation-free path:
                    # re-evaluate the divergence latches against the new
                    # values (Learner.reseed) - a disabled backend never
                    # generates observations, so a stale-seed latch would
                    # otherwise persist until the box takes traffic again
                    self.learner.reseed(bid, b.seed_prefill_tps,
                                        b.seed_cold_load_s)
                # guard off => nothing is enforced (0.6.8): release a hold
                # from an earlier guard-on period instead of stranding the
                # box out of routing until someone re-enables the guard
                st = self.states.get(bid)
                if st is not None and not b.thermal_guard and st.thermal_hold:
                    st.thermal_hold = False
                    log.info("thermal hold released on '%s': guard switched off", bid)
            self._save_config()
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
        if path == "settings/schema" and request.method == "GET":
            # metadata for the dashboard's Advanced settings panel: the
            # auto-treatment fields with their control types, derived from
            # the SETTINGS_UI sets in wp/config.py - the same sets that
            # gate the PATCH door below, so the panel can never offer a key
            # the door rejects. Admin-gated like the rest of this API;
            # carries no values - the panel reads current values from the
            # /_view settings feed.
            return JSONResponse({"schema": settings_ui_schema()})
        if path == "settings" and request.method == "PATCH":
            data = _as_obj(await request.json())
            # contract: every Settings key EXCEPT the denylist (api_keys,
            # admin_password_hash - they have dedicated endpoints below) is
            # editable here; unknown keys are refused so a typo can never
            # pass silently. Same all-or-nothing rule as the backend PATCH
            # above: coerce EVERY value first, apply only if the whole body
            # is valid. A 400 mid-loop would leave earlier keys mutated in
            # memory while the saved file keeps the old ones - and the next
            # unrelated save (password change, backend edit) would persist
            # the half-applied body.
            editable = {f.name for f in fields(Settings)} - SETTINGS_DENY
            staged: dict = {}
            errors: list[str] = []
            for k, v in data.items():
                if k not in editable:
                    if k in SETTINGS_DENY:
                        errors.append(f"{k}: has its own endpoint, "
                                      "not this one")
                    else:
                        errors.append(f"unknown setting: {k}")
                    continue
                try:
                    staged[k] = _coerce_field(cfg.settings, k, v)
                except ValueError as e:
                    errors.append(str(e))
            if errors:
                return JSONResponse({"error": "; ".join(errors)},
                                    status_code=400)
            if "shadow_strategies" in staged:
                # setattr bypasses Settings.__post_init__: normalize here
                # so the dashboard form stores the canonical list too
                staged["shadow_strategies"] = \
                    normalize_shadow_strategies(staged["shadow_strategies"])
            old_listen = (cfg.settings.listen_host, cfg.settings.listen_port)
            for k, v in staged.items():
                setattr(cfg.settings, k, v)
            # knobs copied into components at construction (probe pace,
            # queue bounds, request timeout, watch cadence) only take
            # effect through their reconfigure()/attribute paths
            await self._apply_settings_knobs()
            self._save_config()
            note = (f"settings changed "
                    f"({', '.join(sorted(staged)) or 'no fields'})")
            if (cfg.settings.listen_host,
                    cfg.settings.listen_port) != old_listen:
                note += "; listen address changed - restart to rebind"
            self.events.add("config", note)
            return JSONResponse({"ok": True})
        # ---- client keys: per-key write-only management (settings.api_keys) ----
        # Same contract as backend keys: the plaintext is never returned.
        # Identity for removal is the sha256 fingerprint (_key_fingerprint),
        # not the list position - a position shifts when an entry above it
        # goes, so a stale UI or second tab could delete the wrong key.
        if path == "client-keys" and request.method == "GET":
            return JSONResponse({"keys": [_key_fingerprint(k)
                                          for k in cfg.settings.api_keys]})
        if path == "client-keys" and request.method == "POST":
            data = _as_obj(await request.json())
            raw = data.get("keys")
            if not isinstance(raw, list):
                return JSONResponse({"error": "keys must be a list of strings"},
                                    status_code=400)
            # validate the WHOLE batch before applying any (same contract as
            # the settings PATCH above): a 400 mid-loop must not leave half
            # the keys stored while the saved file keeps the old ones
            cleaned: list[str] = []
            for item in raw:
                if not isinstance(item, str) or not item.strip():
                    return JSONResponse(
                        {"error": "keys must be a list of strings"},
                        status_code=400)
                cleaned.append(item.strip())
            have = {_key_fingerprint(k) for k in cfg.settings.api_keys}
            added_fps: list[str] = []
            for k in cleaned:
                fp = _key_fingerprint(k)
                if fp in have:
                    continue            # de-dupe within the batch AND vs stored
                have.add(fp)
                cfg.settings.api_keys.append(k)
                added_fps.append(fp)
            if added_fps:
                self._save_config()
                # event ring carries fingerprints, never key material
                self.events.add(
                    "config",
                    f"client keys added ({', '.join(added_fps)})")
            return JSONResponse({"ok": True, "added": len(added_fps)})
        if path.startswith("client-keys/") and request.method == "DELETE":
            fp = path.split("/", 1)[1]
            if not re.fullmatch(r"[0-9a-f]{8}", fp):
                return JSONResponse(
                    {"error": "malformed key fingerprint - expected the 8 "
                              "hex characters GET /admin/api/client-keys "
                              "returned"}, status_code=400)
            before = len(cfg.settings.api_keys)
            # remove EVERY key sharing the fingerprint (collision-safe: two
            # stored keys can never be told apart by one fp)
            cfg.settings.api_keys = [k for k in cfg.settings.api_keys
                                     if _key_fingerprint(k) != fp]
            removed = before - len(cfg.settings.api_keys)
            if not removed:
                return JSONResponse(
                    {"error": "no client key matches that fingerprint"},
                    status_code=404)
            self._save_config()
            self.events.add("config", f"client key removed ({fp})")
            return JSONResponse({"ok": True, "removed": removed})
        if path == "config" and request.method == "GET":
            # raw file text: the editor's source of truth is the file, not
            # the in-memory config (an out-of-band edit shows up here too).
            # Unreadable file (first run before any save): serialize memory.
            try:
                with open(self._config_path, encoding="utf-8-sig") as f:
                    text = f.read()
            except OSError:
                text = json.dumps(self.config.to_dict(), indent=2)
            # key material never rides this view (0.8.6): the placeholders
            # are restored on save (backend keys by id, client keys whole)
            return JSONResponse({"config": _redact_config_text(text)})
        if path == "config" and request.method == "POST":
            # The client already JSON.parse-gated the textarea; the server
            # re-validates the same way the file load does, so a clean 400
            # (never a 500) answers every bad edit. Redaction placeholders
            # (0.8.6) are restored from the live config first; a placeholder
            # that matches no stored key rejects the save - the placeholder
            # string itself never reaches the file.
            data = _as_obj(await request.json())
            text = data.get("config")
            if not isinstance(text, str):
                return JSONResponse({"error": "config must be a string"},
                                    status_code=400)
            try:
                parsed = json.loads(text)
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            if not isinstance(parsed, dict):
                return JSONResponse(
                    {"error": f"Config: expected a JSON object, got "
                              f"{type(parsed).__name__}"}, status_code=400)
            restored = False
            # backends[].api_key: placeholder -> the stored literal by id
            b_raw = parsed.get("backends")
            if isinstance(b_raw, list):
                for entry in b_raw:
                    if not (isinstance(entry, dict)
                            and entry.get("api_key") == KEY_PLACEHOLDER):
                        continue
                    bid = entry.get("id")
                    live_b = (self.config.backend(bid)
                              if isinstance(bid, str) else None)
                    if live_b is None or not live_b.api_key:
                        return JSONResponse(
                            {"error": f"the redacted key placeholder for "
                                      f"backend '{bid}' matches no saved key "
                                      f"- retype the key or edit config.json "
                                      f"on disk"}, status_code=400)
                    entry["api_key"] = live_b.api_key
                    restored = True
            # settings.api_keys: the placeholder must be the list's only
            # entry; a save restores the whole stored list
            s_raw = parsed.get("settings")
            if isinstance(s_raw, dict):
                keys = s_raw.get("api_keys")
                if (isinstance(keys, list)
                        and any(k == KEY_PLACEHOLDER for k in keys)):
                    if keys != [KEY_PLACEHOLDER]:
                        return JSONResponse(
                            {"error": "the redacted client-keys placeholder "
                                      "must be the only entry in "
                                      "settings.api_keys - replace the whole "
                                      "list"}, status_code=400)
                    live_keys = self.config.settings.api_keys
                    if not live_keys:
                        return JSONResponse(
                            {"error": "the redacted client-keys placeholder "
                                      "matches no saved client keys - type "
                                      "the new list or edit config.json on "
                                      "disk"}, status_code=400)
                    s_raw["api_keys"] = list(live_keys)
                    restored = True
            try:
                new_cfg = Config.from_dict(parsed)
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            # key/URL tie rule per backend (0.8.6), checked against the
            # parsed-and-restored values. The confirm list only counts with
            # a valid session (CSRF is wrapper-enforced for those).
            authed = self._admin_authed(request)
            confirm_ids = data.get("confirm_key_source")
            confirm_ids = ({i for i in confirm_ids if isinstance(i, str)}
                           if isinstance(confirm_ids, list) else set())
            tied = []
            for b_new in new_cfg.backends:
                live_b = self.config.backend(b_new.id)
                if live_b is None:
                    continue      # new backend: no stored key to move
                tie = _key_url_tie_error(
                    live_b,
                    {"base_url": b_new.base_url, "temp_url": b_new.temp_url,
                     "api_key": b_new.api_key,
                     "api_key_env": b_new.api_key_env},
                    confirmed=b_new.id in confirm_ids and authed,
                    authed=authed)
                if tie:
                    tied.append((b_new.id, tie))
            if tied:
                return JSONResponse(
                    {"error": "; ".join(f"'{bid}': {msg}"
                                        for bid, msg in tied),
                     "code": "key_source_confirmation_required",
                     "backends": [bid for bid, _ in tied]},
                    status_code=400)
            if restored:
                # placeholders were in the text: write canonical JSON with
                # the stored keys restored (formatting normalizes on this
                # path only; keyless saves stay verbatim)
                text = json.dumps(parsed, indent=2)
            note = new_cfg.apply_env_overrides()
            if note:
                log.info("config editor: %s", note)
            self._write_config(text)
            summary = self._announce(
                await self._apply_config(new_cfg), "config saved via editor")
            return JSONResponse({"ok": True, "summary": summary or ""})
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
            self._save_config()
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
        #
        # key/URL tie rule (0.8.6): the fallback only counts while the form
        # still names the STORED backend's base_url. A stored key was
        # declared for that URL; if the form points somewhere else, the
        # stored key is WITHHELD - the probe runs unauthenticated (same
        # open-passes/keyed-flags contract) and the response says so, so
        # the UI never reports "no key required" for a URL that was never
        # tested with a key. Only base_url is compared: temp_url is not
        # probed here. A typed key always wins over all of this.
        key = ""
        withheld = False
        typed = data.get("api_key")
        if isinstance(typed, str) and typed.strip():
            key = typed.strip()
        else:
            bid = data.get("backend_id")
            if isinstance(bid, str) and bid:
                stored = self.config.backend(bid)
                if stored:
                    sk = stored.resolved_key()
                    if (sk and _norm_url(base_url)
                            != _norm_url(stored.base_url)):
                        withheld = True
                    else:
                        key = sk
        skipped = {"checked": False, "ok": None, "key_sent": bool(key),
                   "stored_key_withheld": withheld,
                   "status_code": None, "detail": "skipped"}
        note = ("stored key withheld - the form's base_url differs from the "
                "saved backend's, so the stored key was NOT sent to it"
                if withheld else "")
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
                if note:
                    out["note"] = note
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
                                   "stored_key_withheld": withheld,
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
                               "stored_key_withheld": withheld,
                               "status_code": m.status_code,
                               "detail": f"HTTP {m.status_code}"}
                return JSONResponse(out)
        except (httpx.HTTPError, OSError, httpx.InvalidURL) as e:
            # InvalidURL is a ValueError subclass, not HTTPError: a typo'd
            # port in the form field must answer ok=false, never a 500
            out = {"ok": False, "status_code": None,
                   "latency_ms": round((time.time() - t0) * 1000),
                   "detail": f"{type(e).__name__}: {e}",
                   "auth": dict(skipped)}
            if note:
                out["note"] = note
            return JSONResponse(out)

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

    def _recover_bench_intent(self) -> None:
        """Startup recovery for the seed benchmark's intent marker. A
        marker still on disk means a run ended with the process itself
        (graceful endings clear it in their finally): the config file may
        carry the temporary disable. Restore exactly the recorded
        pre-bench state - a backend that was disabled before the
        benchmark stays disabled - then save and clear."""
        path = marker_path_for(self._config_path)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as e:
            log.warning("bench intent marker %s is unreadable (%s); "
                        "removing it", path, e)
            remove_intent_marker(path)
            return
        backends = data.get("backends") if isinstance(data, dict) else None
        if not isinstance(backends, dict):
            log.warning("bench intent marker %s carries no backend record; "
                        "removing it", path)
            remove_intent_marker(path)
            return
        restored: list[str] = []
        for bid, prior in backends.items():
            b = self.config.backend(bid)
            if b is None:
                log.info("bench intent recovery: backend %s no longer "
                         "exists; nothing to restore", bid)
                continue
            if b.enabled != bool(prior):
                b.enabled = bool(prior)
                restored.append(bid)
        remove_intent_marker(path)
        if restored:
            self._save_config()
            text = ("recovered from an interrupted seed benchmark: "
                    "restored the pre-bench state of "
                    + ", ".join(restored))
            self.events.add("bench", text,
                            backend=restored[0] if len(restored) == 1
                            else None)
            log.info("bench intent recovery: %s", text)
        elif backends:
            log.info("bench intent recovery: pre-bench state already in "
                     "place for %s", ", ".join(backends))

    async def _startup(self):
        self._config_path = getattr(self, "_config_path", "config.json")
        # byte-track the file as it stands at startup: the watcher then
        # reacts only to edits made AFTER the gateway came up
        try:
            with open(self._config_path, "rb") as f:
                self._file_bytes = f.read()
        except OSError:
            self._file_bytes = None
        self._recover_bench_intent()
        self.prober.start()
        self.discoverer.start()
        self.thermal.start()
        self.occupancy.start()
        self._start_config_watch()
        log.info("waypoint up: %d backends, port %d", len(self.config.backends),
                 self.config.settings.listen_port)

    async def _shutdown(self):
        self._stop_config_watch()
        if self._watch_task is not None:
            try:
                await self._watch_task
            except asyncio.CancelledError:
                pass
        await self.bench.shutdown()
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