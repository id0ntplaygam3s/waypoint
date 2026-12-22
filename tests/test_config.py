"""Config (wp/config.py): manual-vs-auto tracking for 0.3.5 auto-discovery.

A field present in the config file (or set through the dashboard) is MANUAL
and always wins; an absent (or null) field is AUTO - detection may fill it,
the dataclass default is the last resort. Saved configs keep AUTO fields
out, so a detected fact is never pinned into config.json behind the
user's back.
"""
from dataclasses import MISSING, fields

from wp.config import AUTO_FIELDS, BACKEND_DEFAULTS, Backend, Config, Settings


def test_present_is_manual_absent_is_auto():
    cfg = Config.from_dict({"backends": [
        {"id": "a", "name": "A", "base_url": "http://a/v1", "slots": 2}]})
    b = cfg.backends[0]
    assert b.is_manual("slots")
    assert not b.is_manual("models")
    assert not b.is_manual("vision")
    assert not b.is_manual("max_context")
    assert not b.is_manual("idle_unload_s")
    # non-auto fields are always manual
    assert b.is_manual("tools")
    assert b.is_manual("seed_decode_tps")


def test_minimal_backend_is_all_auto():
    """The 0.3.5 promise: a backend needs only id, name, base_url."""
    cfg = Config.from_dict({"backends": [
        {"id": "a", "name": "A", "base_url": "http://a/v1"}]})
    b = cfg.backends[0]
    assert all(not b.is_manual(f) for f in AUTO_FIELDS)


def test_null_field_is_auto():
    cfg = Config.from_dict({"backends": [
        {"id": "a", "name": "A", "base_url": "http://a/v1", "vision": None}]})
    assert not cfg.backends[0].is_manual("vision")


def test_old_full_config_stays_all_manual():
    """Upgrade path: everything a pre-0.3.5 config wrote was a deliberate
    choice, so every field stays manual and survives a save round-trip."""
    raw_b = {"id": "a", "name": "A", "base_url": "http://a/v1",
             "tools": True, "vision": True, "max_context": 8192,
             "models": ["m"], "slots": 2, "idle_unload_s": 900.0}
    cfg = Config.from_dict({"backends": [raw_b]})
    b = cfg.backends[0]
    assert all(b.is_manual(f) for f in AUTO_FIELDS)
    saved = Config.to_dict(cfg)["backends"][0]
    for f in AUTO_FIELDS:
        assert saved[f] == raw_b[f]


def test_save_drops_auto_fields():
    cfg = Config.from_dict({"backends": [
        {"id": "a", "name": "A", "base_url": "http://a/v1", "slots": 4}]})
    b = cfg.backends[0]
    b.set_manual("max_context", 2048)          # dashboard pins one more
    saved = Config._backend_to_dict(b)
    assert saved["slots"] == 4 and saved["max_context"] == 2048
    assert "models" not in saved and "vision" not in saved
    assert "idle_unload_s" not in saved
    # reset to auto: the pin leaves the saved record too
    b.reset_auto("max_context")
    saved = Config._backend_to_dict(b)
    assert "max_context" not in saved
    assert b.max_context == 0


def test_untracked_backend_saves_full_and_guesses_manual():
    """Programmatic construction (tests, scripts): no explicit set to
    trust, so is_manual falls back to 'differs from default' and saves
    keep the old full-record behavior."""
    b = Backend(id="x", name="X", base_url="http://x/v1", vision=True)
    assert b.is_manual("vision")               # True != default False
    assert not b.is_manual("slots")            # 1 == default
    saved = Config._backend_to_dict(b)
    assert saved["models"] == [] and saved["slots"] == 1   # full record


def test_set_manual_and_reset_auto():
    b = Backend(id="x", name="X", base_url="http://x/v1")
    assert not b.is_manual("vision")
    b.set_manual("vision", False)              # same as default, but pinned
    assert b.is_manual("vision")
    b.reset_auto("vision")
    assert not b.is_manual("vision")


def test_backend_defaults_mirror_dataclass():
    """Drift guard: BACKEND_DEFAULTS must match the Backend dataclass
    defaults, or 'auto with nothing detected' would silently resolve
    differently from the raw field."""
    for f in fields(Backend):
        if f.name not in AUTO_FIELDS:
            continue
        assert f.name in BACKEND_DEFAULTS
        if f.default is not MISSING:
            assert BACKEND_DEFAULTS[f.name] == f.default
        elif f.default_factory is not MISSING:
            assert BACKEND_DEFAULTS[f.name] == f.default_factory()


def test_client_models_priority():
    b = Backend(id="x", name="X", base_url="http://x/v1")
    b._explicit = {"id", "name", "base_url"}
    # auto: detection fills the model list
    assert b.client_models({"models": ["q5", "q8"]}) == {"q5": "q5", "q8": "q8"}
    # manual: config wins over detection
    b.set_manual("models", ["pinned"])
    assert b.client_models({"models": ["detected"]}) == {"pinned": "pinned"}
    # serves map wins over everything
    b.set_manual("serves", {"client": "wire"})
    assert b.client_models({"models": ["detected"]}) == {"client": "wire"}
    # nothing manual, nothing detected: empty = serve anything
    b2 = Backend(id="y", name="Y", base_url="http://y/v1")
    assert b2.client_models() == {}


def test_discover_interval_default():
    assert Settings().discover_interval_s == 60.0
