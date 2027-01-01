"""Configuration: backends, aliases, quality order, settings.

Secrets rule: API keys are referenced by env-var name (`api_key_env`) or stored
in the state DB encrypted-at-rest-by-nothing-but-file-perms (home lab). Config
files shipped in the repo must contain NO key material - only env var names or
placeholders. Logs and API responses never include key values (see redact.py).

Auto-discovery (0.3.5): a backend needs only id, name and base_url. The
settings fields a backend may omit are the AUTO_FIELDS below - an omitted
field means "auto": the engine's own reports fill it in (persisted in the
state DB, never written back to config.json), and the dataclass default is
the last resort. A field present in the config file (or set through the
dashboard) is MANUAL and always wins over detection. Resolution order:
manual > detected > default - see BackendState.eff() in backends.py.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import MISSING, dataclass, field, asdict, fields
from typing import Any

# Fields auto-discovery may fill. Absent from config = auto (engine report,
# then default). Everything else (tools, seeds, quality, ...) is manual-only.
AUTO_FIELDS = ("models", "vision", "max_context", "slots", "idle_unload_s")

# Fields every saved backend record must carry (constructor-required).
REQUIRED_FIELDS = ("id", "name", "base_url")


def _field_default(name: str) -> Any:
    """The Backend dataclass default for `name` (fresh copy for factories)."""
    for f in fields(Backend):
        if f.name != name:
            continue
        if f.default is not MISSING:
            return f.default
        if f.default_factory is not MISSING:
            return f.default_factory()
        break
    raise KeyError(name)


# What an auto field resolves to when nothing was detected. Mirrors the
# Backend dataclass defaults (0 = unknown, [] = serve anything, 0 = never).
BACKEND_DEFAULTS: dict[str, Any] = {
    "models": [], "vision": False, "max_context": 0, "slots": 1,
    "idle_unload_s": 0.0,
}


def _expected_type(f) -> Any:
    """The type a Backend/Settings field wants, inferred from its default
    (every field here has one; constructor-required fields are strings)."""
    if f.default is not MISSING:
        return type(f.default)
    if f.default_factory is not MISSING:
        return type(f.default_factory())
    return str            # id / name / base_url


def _coerce_field(obj, name: str, val):
    """Type-check one field value against the dataclass default's type and
    return it coerced. Hand-edited config.json, dashboard PATCH bodies and
    raw HTTP requests routinely carry numbers as strings ("slots": "4").
    Unchecked, such values sail through and crash hot paths far from the
    typo - max("4", 1) in the router's slot check is a TypeError that fails
    EVERY chat request. Policy: numeric strings are coerced to int/float
    (intent is clear); "true"/"false"/"1"/"0" to bool; anything else raises
    ValueError naming the field, at the door instead of at dispatch time."""
    want = _expected_type(next(f for f in fields(obj) if f.name == name))
    if want is str:
        if not isinstance(val, str):
            raise ValueError(f"{type(obj).__name__}.{name}: expected a "
                             f"string, got {type(val).__name__}")
    elif want is bool:
        if not isinstance(val, bool) and isinstance(val, str):
            low = val.strip().lower()
            coerced = {"true": True, "1": True,
                       "false": False, "0": False}.get(low)
            if coerced is None:
                raise ValueError(f"{type(obj).__name__}.{name}: expected "
                                 f"a boolean, got {val!r}")
            val = coerced
        elif not isinstance(val, bool):
            # ints are NOT booleans here (JSON true/false is unambiguous)
            raise ValueError(f"{type(obj).__name__}.{name}: expected a "
                             f"boolean, got {val!r}")
    elif want is int:
        if isinstance(val, bool) or not isinstance(val, (int, str)):
            raise ValueError(f"{type(obj).__name__}.{name}: expected an "
                             f"integer, got {val!r}")
        if isinstance(val, str):
            try:
                val = int(val.strip())
            except ValueError:
                raise ValueError(f"{type(obj).__name__}.{name}: expected "
                                 f"an integer, got {val!r}") from None
    elif want is float:
        if isinstance(val, bool) or not isinstance(val, (int, float, str)):
            raise ValueError(f"{type(obj).__name__}.{name}: expected a "
                             f"number, got {val!r}")
        if isinstance(val, str):
            try:
                val = float(val.strip())
            except ValueError:
                raise ValueError(f"{type(obj).__name__}.{name}: expected "
                                 f"a number, got {val!r}") from None
        # float() accepts "inf"/"nan"/"1e400" and JSON parses bare
        # NaN/Infinity literals - all poison ETA math downstream (age < nan
        # is always False; an Infinity seed reads as infinitely fast
        # forever). Same door policy as _check_chat_shape. A huge INT
        # literal (309+ digits - json parses it as an exact int, not a
        # float) overflows isfinite() itself: just as unusable, and the
        # door must still say ValueError naming the field, not let
        # OverflowError escape as a raw traceback / bare 500.
        try:
            ok = math.isfinite(val)
        except OverflowError:
            ok = False
        if not ok:
            raise ValueError(f"{type(obj).__name__}.{name}: expected a "
                             f"finite number, got {val!r}")
    elif want is list:
        if not isinstance(val, list):
            raise ValueError(f"{type(obj).__name__}.{name}: expected a "
                             f"list, got {type(val).__name__}")
        # every list field here is list[str] (models, api_keys, best_order,
        # shadow_strategies). A non-string element reaches hot code far from
        # the typo: api_keys=[123] makes the auth compare raise
        # AttributeError -> 500 on EVERY authenticated request.
        for i, item in enumerate(val):
            if not isinstance(item, str):
                raise ValueError(f"{type(obj).__name__}.{name}[{i}]: expected "
                                 f"a string element, got {type(item).__name__}")
    elif want is dict:
        if not isinstance(val, dict):
            raise ValueError(f"{type(obj).__name__}.{name}: expected an "
                             f"object, got {type(val).__name__}")
        # serves maps client-facing names -> upstream wire ids (str -> str);
        # anything else lands on the wire in /v1/models.
        for k, v in val.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError(f"{type(obj).__name__}.{name}: expected an "
                                 f"object with string keys and values")
    return val


def _coerce_field_types(obj) -> None:
    """Validate/coerce every field of a freshly built Backend/Settings."""
    for f in fields(obj):
        val = getattr(obj, f.name)
        if val is None:
            continue                      # filtered/optional-null: skip
        new = _coerce_field(obj, f.name, val)
        if new is not val:
            setattr(obj, f.name, new)


@dataclass
class Backend:
    id: str
    name: str
    base_url: str                      # e.g. http://192.0.2.10:8080/v1
    api_key_env: str = ""              # env var holding the upstream key
    api_key: str = ""                  # direct value (local config file only; never in repo config)
    enabled: bool = True
    # capabilities. AUTO_FIELDS entries may be omitted (= auto: engine
    # report wins, then the default here); everything else is manual.
    # Resolution lives in BackendState.eff() (backends.py):
    # manual > detected > default.
    tools: bool = True
    vision: bool = False
    max_context: int = 0               # 0 = unknown
    models: list[str] = field(default_factory=list)   # upstream model ids served here
    # client-facing name -> upstream wire id. Empty = identity on `models`.
    # Lets one logical model (e.g. "mistral-7b") reach boxes that advertise
    # different upstream ids ("mistral-7b-q5_k_m" vs plain).
    serves: dict = field(default_factory=dict)
    slots: int = 1                     # parallel inference slots (verified per machine)
    # learning seeds (overwritten by the learner from real traffic)
    seed_decode_tps: float = 0.0       # tokens/sec generation
    seed_prefill_tps: float = 0.0      # tokens/sec prompt processing
    seed_cold_load_s: float = 0.0      # seconds to load model when unloaded
    idle_unload_s: float = 0.0         # engine unloads after this idle (0 = never)
    health_url: str = ""               # non-waking probe URL (default: base_url host + /health)
    # GPU thermal guard (0.4.5, opt-in): poll temperature, hold this backend
    # out of routing while hot, release when cool. The hold is runtime-only -
    # it never touches `enabled`, so a manual disable survives a cool-down.
    thermal_guard: bool = False
    thermal_disable_c: float = 90.0    # hold at or above this temperature
    thermal_resume_c: float = 70.0     # release at or below this temperature
    temp_url: str = ""                 # explicit JSON temperature endpoint (default: engine /metrics)
    # engine family pin (0.7.0): display-only label for the dashboard badge -
    # set it for engines that cannot be fingerprinted safely (wp/engines.py
    # explains which and why). Empty = auto: fingerprint from the engine's
    # own reports. Routing never reads this field.
    engine: str = ""
    # "best" ordering is user-configured (mission rule 5): higher = better quality.
    quality: int = 0

    def __post_init__(self):
        _coerce_field_types(self)
        # cross-field door rule: hysteresis needs a real gap, or the guard
        # would oscillate engage/release on a single reading
        if self.thermal_resume_c >= self.thermal_disable_c:
            raise ValueError(
                f"Backend.{self.id}: thermal_resume_c "
                f"({self.thermal_resume_c}) must be below thermal_disable_c "
                f"({self.thermal_disable_c})")
        # Which fields were set explicitly (present in the config file, or
        # sent through the dashboard). None = untracked (programmatic
        # construction, e.g. tests): is_manual() then falls back to "value
        # differs from the dataclass default => manual", which keeps old
        # call-site behavior intact.
        self._explicit: set[str] | None = None

    # ---------- manual vs auto (see module docstring) ----------
    def is_manual(self, f: str) -> bool:
        """True when `f` was set explicitly and detection must not override it."""
        if f not in AUTO_FIELDS:
            return True
        if self._explicit is not None:
            return f in self._explicit
        return getattr(self, f) != _field_default(f)

    def set_manual(self, f: str, v) -> None:
        """Set `f` and mark it manual (dashboard edit / config write).
        Values are type-checked like a config load: a PATCH body with
        "slots": "4" must not put a string into a running backend."""
        self._ensure_tracked()
        if f in Backend.__dataclass_fields__ and v is not None:
            v = _coerce_field(self, f, v)
        # pin AFTER coercion succeeded: a rejected value must not leave the
        # field marked manual - that would save it at its old default forever
        # and detection could never fill it again.
        self._explicit.add(f)          # type: ignore[union-attr]
        setattr(self, f, v)

    def reset_auto(self, f: str) -> None:
        """Drop the manual value of `f`: back to the default, detection may
        fill it again on the next discovery pass."""
        self._ensure_tracked()
        self._explicit.discard(f)      # type: ignore[union-attr]
        setattr(self, f, _field_default(f))

    def _ensure_tracked(self) -> None:
        """Start tracking from the current state: every field that differs
        from its default counts as explicit (same heuristic as untracked
        is_manual), so a partial dashboard edit never silently drops the
        rest on the next save."""
        if self._explicit is None:
            self._explicit = {f.name for f in fields(self)
                              if f.name not in ("id", "name", "base_url")
                              and getattr(self, f.name) != _field_default(f.name)}

    def client_models(self, detected: dict | None = None) -> dict:
        """client-facing name -> wire id (identity over `models` if no map).

        `serves` is a manual mapping and always wins. Otherwise the model
        list comes from eff(): manual > detected > default (empty = serve
        anything)."""
        if self.serves:
            return dict(self.serves)
        if self.is_manual("models"):
            models = self.models
        else:
            models = (detected or {}).get("models") or []
        return {m: m for m in models}

    def resolved_key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""

    def effective_health_url(self) -> str:
        if self.health_url:
            return self.health_url
        base = self.base_url.rstrip("/")
        # base ends with /v1 typically; health lives at host root
        host = base[: -len("/v1")] if base.endswith("/v1") else base
        return host + "/health"


# Policy names the shadow comparison knows about (0.8.0 docs + dashboard
# tooltips). Extras beyond this list are allowed - they are stored the same
# way and never routed - so validation is format-level, not a hard set.
SHADOW_STRATEGIES = ("round_robin", "fixed_priority")


def normalize_shadow_strategies(vals) -> list[str]:
    """Canonical form for shadow_strategies: trim, drop empties, remove
    duplicates (first mention wins). Every door runs this - the file load,
    the editor, the dashboard PATCH - so all three store the same list."""
    out: list[str] = []
    for v in vals:
        v = v.strip()
        if v and v not in out:
            out.append(v)
    return out


@dataclass
class Settings:
    listen_host: str = "0.0.0.0"
    listen_port: int = 4010
    api_keys: list[str] = field(default_factory=list)     # client keys for /v1/*
    default_model: str = ""                               # what auto/fast/best resolve to
    admin_password_hash: str = ""                          # pbkdf2 for dashboard/admin
    # Dashboard edit policy: false (default) = the admin API is open - anyone
    # who can reach the page may add/edit/delete; true = edits require the
    # admin password (session + CSRF, the pre-existing behaviour). Compose
    # surface: WP_LOGIN_REQUIRED env var overrides this (see run()).
    login_required: bool = False
    probe_interval_s: float = 0.5                          # fast /health pace (rule: busy/suspect backend detected off <= 2 s)
    probe_idle_interval_s: float = 4.0                     # slow pace for quiet (idle + healthy) backends; 0 = always fast
    probe_timeout_s: float = 0.8
    probe_fail_strikes: int = 2                            # consecutive failures => offline
    discover_interval_s: float = 60.0                      # metadata poll (/props, /v1/models) cadence; 0 = disabled
    # Adaptive queue admission (0.5.1): the deadline a queued request is
    # judged against is DERIVED from the fleet - p90 of the in-system
    # lifetimes jobs of the current regime actually take, times
    # queue_deadline_margin - re-evaluated while the request waits. A shed
    # is retryable (429 + Retry-After), never the old terminal 502.
    queue_max_wait_s: float = 120.0                        # FLOOR of the deadline (fast fleets keep this exactly)
    queue_deadline_margin: float = 1.4                     # x observed p90 lifetime = queue deadline
    queue_ceiling_s: float = 0.0                           # hard bound on the deadline; 0 = derive freely
    queue_stall_limit_s: float = 0.0                       # shed waiters after this much fleet silence; 0 = derive (2x p90, min 90 s)
    # Background wake: after this many requests in a burst went to a slower
    # box because a much faster one was unloaded, load the faster one behind
    # the scenes. Idle unload is unchanged. 0 = off. See docs/concepts.md.
    wake_faster_after: int = 0
    # Anti-stall divert: a queued job behind a full best machine escapes to
    # a machine with a free slot NOW after this long. Younger jobs escape
    # earlier too when a free machine is within divert_slop of the full
    # machine's projected wait; 0 = every job escapes as soon as any
    # machine is free. See docs/concepts.md.
    divert_wait_s: float = 20.0
    divert_slop: float = 0.25                            # a free box up to this fraction slower (total ETA) still wins a young job
    stickiness_ttl_s: float = 900.0
    output_len_default: int = 400                          # guess before learning
    request_timeout_s: float = 600.0
    # seed-divergence warning (fleet audit 2027-01-01): how far a learned
    # metric (prefill rate, cold load) may drift from its config seed
    # before the gateway warns - ONE event per episode plus a tag in the
    # Learned-stats table. Bidirectional; the latch re-arms below the
    # threshold. 0 = off. Hot-reloadable.
    seed_divergence_ratio: float = 3.0
    # auto-reset learned stats on engine change (fleet audit 2027-01-01):
    # discovery resolves the engine family badge-order-minus-pin (the
    # /health service string first, shape fingerprint as fallback) and
    # feeds the family-change watch; when it changes on consecutive polls
    # the learned rates - which still describe the OLD engine - are reset
    # and an event records the flip (the event fires in both knob states;
    # the knob gates only the reset). Manual seed config is never
    # touched. Hot-reloadable.
    auto_reset_on_engine_change: bool = True
    # off by default: the comparison is a debugging/observability aid, so
    # operators opt in explicitly (dashboard checkboxes or config file)
    shadow_strategies: list[str] = field(default_factory=list)
    best_order: list[str] = field(default_factory=list)    # backend ids, best first (rule 5)
    # thermal guard poll cadence (0.4.5): how often each guarded backend's
    # temperature is read. 0 disables polling (guards idle). Temperature
    # moves in tens of seconds, so this stays far slower than /health.
    thermal_interval_s: float = 20.0
    # engine-reported occupancy poll cadence: how often each backend's
    # /metrics live block is read, so work that bypasses the gateway
    # (direct client traffic) is visible to routing. 0 disables polling -
    # the router keeps its slot-blind picture, exactly the pre-feature
    # behavior. Readings older than 3 poll intervals are ignored, so an
    # engine that does not report simply never engages the feature.
    occupancy_interval_s: float = 0.0
    # Hot config reload (0.8.0): how often the RUNNING gateway re-reads
    # config.json and applies what changed - settings, backend add/remove/
    # edit, component knobs - with no restart. Content-polling: any edit
    # path works (scp, docker cp, the NAS share, an editor), and the file
    # the gateway saved itself is byte-tracked, so a dashboard save never
    # re-triggers a reload. 0 = off (restart to apply file edits).
    config_watch_s: float = 5.0
    # Dashboard tooltips (0.8.2): on/off and how long a tip stays up before
    # it hides itself - the 2.5 s feed refresh no longer cuts a long tip
    # short. A duration of 0 keeps a tip until the pointer/focus moves away.
    # Stored server-side like any setting; the dashboard applies them.
    tooltips_enabled: bool = True
    tooltip_duration_s: float = 10.0

    def __post_init__(self):
        _coerce_field_types(self)
        # after coercion every element is a str, so normalization is safe
        self.shadow_strategies = \
            normalize_shadow_strategies(self.shadow_strategies)


# ---------- Settings panel treatments (dashboard metadata) ----------
# Every Settings field belongs to EXACTLY ONE treatment (pinned by
# tests/test_config.py). The dashboard Settings panel and the settings
# PATCH contract are both derived from these sets, so the panel can never
# offer a key the door rejects, and no key can ship without a treatment:
#   rich     - hand-built controls in the Live settings panel
#   auto     - typed controls generated from the SETTINGS_UI metadata
#   readonly - shown in the read-only summary, never editable in a panel
#   deny     - never editable through the settings door at all: these
#              fields have dedicated admin flows (client keys, password)
SETTINGS_RICH = frozenset({"default_model", "best_order", "shadow_strategies",
                           "tooltips_enabled", "tooltip_duration_s"})
SETTINGS_READONLY = frozenset()
SETTINGS_DENY = frozenset({"api_keys", "admin_password_hash"})

# Presentation metadata for the auto treatment, in section order (the
# schema endpoint preserves it). Every label/tip must match the comment
# on the Settings field it describes; ASCII only.
SETTINGS_UI: dict[str, dict] = {
    # ---- Listener & access ----
    "listen_host": {"section": "Listener & access", "label": "Listen host",
                    "tip": "Address the gateway binds to. Default 0.0.0.0 "
                           "(every interface). Startup-bound: the change is "
                           "saved, but the socket only rebinds on restart.",
                    "restart": True},
    "listen_port": {"section": "Listener & access", "label": "Listen port",
                    "tip": "Port the gateway listens on (map with WP_PORT). "
                           "Default 4010. Startup-bound: the change is "
                           "saved, but the socket only rebinds on restart.",
                    "restart": True},
    "login_required": {"section": "Listener & access",
                       "label": "Require admin login",
                       "tip": "Off: the admin API is open to anyone who can "
                              "reach the page. On: edits require the admin "
                              "password (session + CSRF). Default off - "
                              "turn it on before exposing the gateway "
                              "beyond your LAN."},
    # ---- Probing & discovery ----
    "probe_interval_s": {"section": "Probing & discovery",
                         "label": "Probe interval (s)",
                         "tip": "Fast /health pace for busy or suspect "
                                "backends. Default 0.5."},
    "probe_idle_interval_s": {"section": "Probing & discovery",
                              "label": "Idle probe interval (s)",
                              "tip": "Slow pace for quiet healthy backends. "
                                     "Default 4; 0 = always fast."},
    "probe_timeout_s": {"section": "Probing & discovery",
                        "label": "Probe timeout (s)",
                        "tip": "How long a health probe may take before it "
                               "counts as a failure. Default 0.8."},
    "probe_fail_strikes": {"section": "Probing & discovery",
                           "label": "Probe fail strikes",
                           "tip": "Consecutive probe failures before a "
                                  "backend goes offline. Default 2."},
    "discover_interval_s": {"section": "Probing & discovery",
                            "label": "Discovery interval (s)",
                            "tip": "Metadata poll (/props, /v1/models) "
                                   "cadence. Default 60; 0 = disabled."},
    "thermal_interval_s": {"section": "Probing & discovery",
                           "label": "Thermal poll interval (s)",
                           "tip": "How often each guarded backend reports "
                                  "its GPU temperature. Default 20; "
                                  "0 = polling disabled."},
    "occupancy_interval_s": {"section": "Probing & discovery",
                             "label": "Occupancy poll interval (s)",
                             "tip": "How often each backend's live slot "
                                    "usage is read, so direct client "
                                    "traffic is visible to routing. "
                                    "Default 0 (disabled - the router "
                                    "stays slot-blind)."},
    # ---- Queue & routing ----
    "queue_max_wait_s": {"section": "Queue & routing",
                         "label": "Queue max wait (s)",
                         "tip": "Floor of the adaptive queue deadline - "
                                "waiters past it are shed with a retryable "
                                "429. Default 120; fast fleets keep this "
                                "exactly."},
    "queue_deadline_margin": {"section": "Queue & routing",
                              "label": "Queue deadline margin",
                              "tip": "Multiplier on the observed p90 "
                                     "in-system lifetime that becomes the "
                                     "queue deadline. Default 1.4."},
    "queue_ceiling_s": {"section": "Queue & routing",
                        "label": "Queue ceiling (s)",
                        "tip": "Hard bound on the queue deadline. Default "
                               "0 (derive freely from fleet stats)."},
    "queue_stall_limit_s": {"section": "Queue & routing",
                            "label": "Queue stall limit (s)",
                            "tip": "Shed waiters after this much fleet "
                                   "silence. Default 0 (derive: 2x p90, "
                                   "min 90 s)."},
    "divert_wait_s": {"section": "Queue & routing", "label": "Divert wait (s)",
                      "tip": "A queued job behind a full machine escapes to "
                             "a machine with a free slot after this long. "
                             "Default 20; 0 = every job escapes as soon as "
                             "any machine is free."},
    "divert_slop": {"section": "Queue & routing", "label": "Divert slop",
                    "tip": "A free box up to this fraction slower (total "
                           "ETA) still wins a young job. Default 0.25."},
    "stickiness_ttl_s": {"section": "Queue & routing",
                         "label": "Stickiness TTL (s)",
                         "tip": "How long an x-waypoint-session header "
                                "keeps landing on the same backend. "
                                "Default 900 (15 min)."},
    "output_len_default": {"section": "Queue & routing",
                           "label": "Output length default",
                           "tip": "Generated-token guess used before the "
                                  "learner observes real jobs. Default "
                                  "400."},
    "request_timeout_s": {"section": "Queue & routing",
                          "label": "Request timeout (s)",
                          "tip": "Timeout applied to requests forwarded "
                                 "upstream. Default 600 (10 min)."},
    "wake_faster_after": {"section": "Queue & routing",
                          "label": "Wake faster after",
                          "tip": "After this many burst requests went to a "
                                 "slower box because a much faster one was "
                                 "unloaded, load the faster one in the "
                                 "background. Default 0 (off)."},
    # ---- Learning & seeds ----
    "seed_divergence_ratio": {"section": "Learning & seeds",
                              "label": "Seed divergence ratio",
                              "tip": "How far a learned metric (prefill "
                                     "rate, cold load) may drift from its "
                                     "config seed before the gateway "
                                     "warns: one event per episode plus a "
                                     "tag in the Learned-stats table. "
                                     "Bidirectional; the warning re-arms "
                                     "once the gap closes. Default 3.0; "
                                     "0 = off."},
    "auto_reset_on_engine_change": {"section": "Learning & seeds",
                                    "label": "Reset stats on engine change",
                                    "tip": "When discovery sees a backend's "
                                           "engine family change (three "
                                           "consecutive polls), reset the "
                                           "learned stats - they still "
                                           "describe the old engine - and "
                                           "log an event either way. "
                                           "Manual seed config is never "
                                           "touched. Default on."},
    # ---- Hot reload ----
    "config_watch_s": {"section": "Hot reload", "label": "Config watch (s)",
                       "tip": "How often the running gateway re-reads "
                              "config.json and applies what changed - "
                              "settings, backends, knobs. Default 5; "
                              "0 = off (restart to apply)."},
}


def settings_ui_schema() -> list[dict]:
    """Admin-only schema for the dashboard's Advanced settings panel: the
    auto-treatment fields with their control type and dataclass default,
    grouped by section in SETTINGS_UI order. The default rides along so
    the panel can offer "reset to defaults" without a second source of
    truth; it is factory metadata, never a live value. Kept out of the
    public /_view feed - the dashboard fetches it from an admin route,
    the same gate as the rest of the admin API."""
    types = {bool: "bool", int: "int", float: "float", str: "str",
             list: "list", dict: "object"}
    by_name = {f.name: f for f in fields(Settings)}
    sections: dict[str, list[dict]] = {}
    for name, meta in SETTINGS_UI.items():
        f = by_name[name]
        default = (f.default if f.default is not MISSING
                   else f.default_factory())
        sections.setdefault(meta["section"], []).append({
            "key": name,
            "label": meta["label"],
            "tip": meta["tip"],
            "type": types.get(type(default), "str"),
            "restart": bool(meta.get("restart", False)),
            "default": default,
        })
    return [{"section": s, "fields": fs} for s, fs in sections.items()]


@dataclass
class Config:
    settings: Settings = field(default_factory=Settings)
    backends: list[Backend] = field(default_factory=list)

    # ---------- persistence ----------
    @staticmethod
    def load(path: str) -> "Config":
        # utf-8-sig: a config hand-edited on Windows (Notepad, some editors)
        # carries a UTF-8 BOM, which plain utf-8 + json.load rejects - the
        # whole service then refuses to start on an invisible character.
        # utf-8-sig reads BOM-less files identically.
        with open(path, encoding="utf-8-sig") as f:
            raw = json.load(f)
        return Config.from_dict(raw)

    def apply_env_overrides(self) -> str | None:
        """Deployment-surface overrides, applied right after Config.load.
        The compose file is where a deployment is tuned, so env wins over
        config.json for the login policy:

          WP_LOGIN_REQUIRED  true/1/yes/on or false/0/no/off (empty = unset,
                             keep the config.json value / default)

        Returns a human-readable note for the startup log, or None when the
        environment said nothing. A typo'd value is a startup ValueError -
        the same door rule as every config field: a flag that silently
        flipped the admin login policy the wrong way is exactly the
        surprise this prevents.
        """
        raw = os.environ.get("WP_LOGIN_REQUIRED")
        if raw is None:
            return None
        val = raw.strip().lower()
        if val in ("1", "true", "yes", "on"):
            self.settings.login_required = True
        elif val in ("", "0", "false", "no", "off"):
            # "" covers compose's ${WP_LOGIN_REQUIRED:-} passing an empty
            # string when the operator never set it: unset stays unset
            self.settings.login_required = False
        else:
            raise ValueError("WP_LOGIN_REQUIRED: expected true/false "
                             f"(also 1/0, yes/no, on/off), got {raw!r}")
        return ("WP_LOGIN_REQUIRED: admin login "
                + ("required" if self.settings.login_required
                   else "not required (open admin API)"))

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "Config":
        # Door contract, same policy as _coerce_field: a hand-edited
        # config.json must fail with a named ValueError - a readable
        # reason at load, a clean 400 on the admin routes - never a raw
        # AttributeError/TypeError traceback from a structure assumption
        # ("settings": null, "backends": 5, a JSON list at the top level
        # and a string backend entry all used to escape as tracebacks).
        if not isinstance(raw, dict):
            raise ValueError(f"Config: expected a JSON object, got "
                             f"{type(raw).__name__}")
        s_raw = raw.get("settings")
        if s_raw is None:
            s_raw = {}                     # absent/null = unset, use defaults
        if not isinstance(s_raw, dict):
            raise ValueError(f"Config.settings: expected an object, got "
                             f"{type(s_raw).__name__}")
        # null = "unset, use the default" - same as for a backend's auto
        # fields below. No Settings field accepts null (every one has a
        # real default) and _coerce_field_types skips None, so an
        # unfiltered null would sail through the door into runtime
        # consumers: probe_interval_s=None wedges the prober's pace,
        # default_model=None breaks alias resolution far from the typo.
        settings = Settings(**{k: v for k, v in s_raw.items()
                               if k in Settings.__dataclass_fields__
                               and v is not None})
        backends = []
        b_raw = raw.get("backends")
        if b_raw is None:
            b_raw = []                     # absent/null = no backends yet
        if not isinstance(b_raw, list):
            raise ValueError(f"Config.backends: expected a list, got "
                             f"{type(b_raw).__name__}")
        for i, b in enumerate(b_raw):
            if not isinstance(b, dict):
                raise ValueError(f"Config.backends[{i}]: expected an "
                                 f"object, got {type(b).__name__}")
            # A key present in the file is MANUAL; a key absent (or null) is
            # auto - detection may fill it, the default is the last resort.
            known = {k: v for k, v in b.items()
                     if k in Backend.__dataclass_fields__ and v is not None}
            try:
                be = Backend(**known)
            except TypeError as e:
                # a required field (id/name/base_url) missing or nulled
                raise ValueError(f"Config.backends[{i}]: {e}") from None
            be._explicit = set(known.keys())
            backends.append(be)
        return Config(settings=settings, backends=backends)

    def to_dict(self) -> dict[str, Any]:
        return {"settings": asdict(self.settings),
                "backends": [self._backend_to_dict(b) for b in self.backends]}

    @staticmethod
    def _backend_to_dict(b: Backend) -> dict:
        """Save form: required fields + whatever was set explicitly.

        Auto fields stay OUT of the file (that is what "auto" means), so a
        detected fact never gets pinned into config.json behind the user's
        back. Untracked backends (built in code, never from a file) save in
        full - the old behavior - because there is no explicit set to trust.
        """
        d = asdict(b)
        if b._explicit is None:
            return d
        keep = set(REQUIRED_FIELDS) | b._explicit
        return {k: v for k, v in d.items() if k in keep}

    def save(self, path: str) -> str:
        """Write config.json atomically; returns the exact text written so
        callers can byte-track it (the 0.8.0 config watcher must not
        re-apply what the gateway saved itself)."""
        tmp = path + ".tmp"
        text = json.dumps(self.to_dict(), indent=2)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
        return text

    def backend(self, backend_id: str) -> Backend | None:
        return next((b for b in self.backends if b.id == backend_id), None)