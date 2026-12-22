"""Configuration: backends, aliases, quality order, settings.

Secrets rule: API keys are referenced by env-var name (`api_key_env`) or stored
in the state DB encrypted-at-rest-by-nothing-but-file-perms (home lab). Config
files shipped in the repo must contain NO key material - only env var names or
placeholders. Logs and API responses never include key values (see redact.py).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Backend:
    id: str
    name: str
    base_url: str                      # e.g. http://192.0.2.10:8080/v1
    api_key_env: str = ""              # env var holding the upstream key
    api_key: str = ""                  # direct value (local config file only; never in repo config)
    enabled: bool = True
    # capabilities (defaults; engine-reported facts from /health win while
    # reachable - see BackendState.observed in backends.py)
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

    def client_models(self) -> dict:
        """client-facing name -> wire id (identity over `models` if no map)."""
        if self.serves:
            return dict(self.serves)
        return {m: m for m in self.models}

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
        backends = [Backend(**{k: v for k, v in b.items() if k in Backend.__dataclass_fields__})
                    for b in raw.get("backends", [])]
        return Config(settings=settings, backends=backends)

    def to_dict(self) -> dict[str, Any]:
        return {"settings": asdict(self.settings), "backends": [asdict(b) for b in self.backends]}

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, path)

    def backend(self, backend_id: str) -> Backend | None:
        return next((b for b in self.backends if b.id == backend_id), None)