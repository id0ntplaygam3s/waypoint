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
    # "best" ordering is user-configured (mission rule 5): higher = better quality.
    quality: int = 0

    def __post_init__(self):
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
        """Set `f` and mark it manual (dashboard edit / config write)."""
        self._ensure_tracked()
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


@dataclass
class Settings:
    listen_host: str = "0.0.0.0"
    listen_port: int = 4010
    api_keys: list[str] = field(default_factory=list)     # client keys for /v1/*
    default_model: str = ""                               # what auto/fast/best resolve to
    admin_password_hash: str = ""                          # pbkdf2 for dashboard/admin
    probe_interval_s: float = 0.5                          # fast /health pace (rule: busy/suspect backend detected off <= 2 s)
    probe_idle_interval_s: float = 4.0                     # slow pace for quiet (idle + healthy) backends; 0 = always fast
    probe_timeout_s: float = 0.8
    probe_fail_strikes: int = 2                            # consecutive failures => offline
    discover_interval_s: float = 60.0                      # metadata poll (/props, /v1/models) cadence; 0 = disabled
    queue_max_wait_s: float = 120.0                        # safety net before forced dispatch
    stickiness_ttl_s: float = 900.0
    output_len_default: int = 400                          # guess before learning
    request_timeout_s: float = 600.0
    shadow_strategies: list[str] = field(default_factory=lambda: ["round_robin", "fixed_priority"])
    best_order: list[str] = field(default_factory=list)    # backend ids, best first (rule 5)


@dataclass
class Config:
    settings: Settings = field(default_factory=Settings)
    backends: list[Backend] = field(default_factory=list)

    # ---------- persistence ----------
    @staticmethod
    def load(path: str) -> "Config":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return Config.from_dict(raw)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "Config":
        s_raw = raw.get("settings", {})
        settings = Settings(**{k: v for k, v in s_raw.items() if k in Settings.__dataclass_fields__})
        backends = []
        for b in raw.get("backends", []):
            # A key present in the file is MANUAL; a key absent (or null) is
            # auto - detection may fill it, the default is the last resort.
            known = {k: v for k, v in b.items()
                     if k in Backend.__dataclass_fields__ and v is not None}
            be = Backend(**known)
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

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, path)

    def backend(self, backend_id: str) -> Backend | None:
        return next((b for b in self.backends if b.id == backend_id), None)