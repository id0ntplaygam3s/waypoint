"""Config (wp/config.py): manual-vs-auto tracking for 0.3.5 auto-discovery.

A field present in the config file (or set through the dashboard) is MANUAL
and always wins; an absent (or null) field is AUTO - detection may fill it,
the dataclass default is the last resort. Saved configs keep AUTO fields
out, so a detected fact is never pinned into config.json behind the
user's back.
"""
from dataclasses import MISSING, fields

import pytest

from wp.config import (AUTO_FIELDS, BACKEND_DEFAULTS, Backend, Config,
                        SETTINGS_DENY, SETTINGS_RICH, SETTINGS_READONLY,
                        SETTINGS_UI, SHADOW_STRATEGIES, Settings,
                        normalize_shadow_strategies, settings_ui_schema)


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


# ---------- type validation at the door (full-codebase audit F2) ----------

def test_numeric_strings_coerced_on_load():
    """A hand-edited config with "slots": "4" used to sail through to the
    router, where max("4", 1) raised TypeError and failed every chat
    request. Numeric strings are now coerced at load, with intent clear."""
    cfg = Config.from_dict({"settings": {"listen_port": "4011"},
                            "backends": [{"id": "a", "name": "A",
                                          "base_url": "http://a/v1",
                                          "slots": "4", "enabled": "true",
                                          "seed_decode_tps": "85"}]})
    b, s = cfg.backends[0], cfg.settings
    assert s.listen_port == 4011 and isinstance(s.listen_port, int)
    assert b.slots == 4 and isinstance(b.slots, int)
    assert b.enabled is True
    assert b.seed_decode_tps == 85.0


def test_ambiguous_types_rejected_with_field_name():
    with pytest.raises(ValueError, match=r"Backend\.slots"):
        Config.from_dict({"backends": [{"id": "a", "name": "A",
                                        "base_url": "http://a/v1",
                                        "slots": "lots"}]})
    with pytest.raises(ValueError, match=r"Backend\.id"):
        Config.from_dict({"backends": [{"id": 7, "name": "A",
                                        "base_url": "http://a/v1"}]})
    with pytest.raises(ValueError, match=r"Backend\.models"):
        Config.from_dict({"backends": [{"id": "a", "name": "A",
                                        "base_url": "http://a/v1",
                                        "models": "q5_k_m"}]})
    with pytest.raises(ValueError, match=r"Settings\.listen_port"):
        Settings(listen_port="not-a-port")


def test_bom_prefixed_config_loads(tmp_path):
    """A config hand-edited on Windows carries a UTF-8 BOM; plain utf-8 +
    json.load rejects it and the service refuses to start on an invisible
    character. utf-8-sig accepts both flavors."""
    import json
    p = tmp_path / "config.json"
    body = json.dumps({"backends": [{"id": "a", "name": "A",
                                     "base_url": "http://a/v1"}]})
    p.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    cfg = Config.load(str(p))
    assert cfg.backends[0].id == "a"
    # BOM-less file still loads
    p.write_bytes(body.encode("utf-8"))
    assert Config.load(str(p)).backends[0].id == "a"


def test_set_manual_validates_like_a_load():
    """The dashboard PATCH path writes through set_manual - it must not be
    a bypass around the type checks."""
    b = Backend(id="x", name="X", base_url="http://x/v1")
    b.set_manual("slots", "4")
    assert b.slots == 4 and b.is_manual("slots")
    with pytest.raises(ValueError, match=r"Backend\.slots"):
        b.set_manual("slots", "lots")
    assert b.slots == 4          # rejected value did not stick
    assert b.is_manual("slots")  # the earlier VALID pin still stands
    # Review finding (diff pass #1): a rejected value must not leave the
    # field pinned manual - that would save it at its old default forever
    # and detection could never fill it again.
    b2 = Backend(id="y", name="Y", base_url="http://y/v1")
    with pytest.raises(ValueError, match=r"Backend\.slots"):
        b2.set_manual("slots", "lots")
    assert b2.slots == 1                          # untouched default
    assert not b2.is_manual("slots")              # still auto
    assert "slots" not in Config._backend_to_dict(b2)   # not pinned into the file


def test_nonfinite_numbers_and_bad_elements_rejected():
    """Review finding (diff pass #1): float() accepts inf/nan and JSON
    parses bare NaN/Infinity literals - an Infinity seed would read as
    infinitely fast forever, a nan TTL kills stickiness silently. And
    list/dict containers carried unchecked element types - api_keys=[123]
    raises AttributeError inside the auth compare, 500-ing EVERY
    authenticated request. The door closes both."""
    with pytest.raises(ValueError, match=r"Settings\.stickiness_ttl_s"):
        Settings(stickiness_ttl_s="nan")
    with pytest.raises(ValueError, match=r"Settings\.stickiness_ttl_s"):
        Settings(stickiness_ttl_s=float("inf"))
    with pytest.raises(ValueError, match=r"Backend\.seed_decode_tps"):
        Config.from_dict({"backends": [{"id": "a", "name": "A",
                                        "base_url": "http://a/v1",
                                        "seed_decode_tps": "1e400"}]})
    with pytest.raises(ValueError, match=r"Backend\.seed_decode_tps"):
        Config.from_dict({"backends": [{"id": "a", "name": "A",
                                        "base_url": "http://a/v1",
                                        "seed_decode_tps": float("inf")}]})
    with pytest.raises(ValueError, match=r"Settings\.api_keys\[0\]"):
        Settings(api_keys=[123])
    with pytest.raises(ValueError, match=r"Backend\.models\[1\]"):
        Backend(id="a", name="A", base_url="http://a/v1", models=["ok", 5])
    with pytest.raises(ValueError, match=r"Backend\.serves"):
        Backend(id="a", name="A", base_url="http://a/v1", serves={"a": 1})


def test_huge_integer_literal_rejected_as_finite_violation():
    """Regression (final review, R4 residual): JSON parses a 309+ digit
    integer literal as an exact int, not a float - math.isfinite() on it
    raises OverflowError, which escaped the coercion door as a raw
    traceback at startup and a bare 500 on the admin routes instead of
    the promised field-named ValueError (clean 400)."""
    huge = int("1" + "0" * 400)          # > float max, exact int in JSON
    with pytest.raises(ValueError, match=r"Settings\.probe_timeout_s"):
        Settings(probe_timeout_s=huge)
    with pytest.raises(ValueError, match=r"Backend\.seed_decode_tps"):
        Config.from_dict({"backends": [{"id": "a", "name": "A",
                                        "base_url": "http://a/v1",
                                        "seed_decode_tps": huge}]})


def test_null_settings_field_falls_back_to_default():
    """Regression (final review, F2 residual): a null in the settings
    block of config.json skipped validation entirely (_coerce_field_types
    passes None through) and landed in runtime consumers -
    probe_interval_s=None wedges the prober pace, default_model=None
    breaks alias resolution. null means "unset, use the default", the
    same as for a backend's auto fields."""
    cfg = Config.from_dict({"settings": {"probe_interval_s": None,
                                         "default_model": None},
                            "backends": []})
    assert cfg.settings.probe_interval_s == 0.5
    assert cfg.settings.default_model == ""


def test_hostile_top_level_config_gets_named_value_error():
    """Regression (final review): the config structure itself was
    assumed - "settings": null, "backends": 5, a JSON list at the top
    level, a string backend entry and a backend entry with a required
    field nulled all escaped from_dict as raw AttributeError/TypeError
    tracebacks instead of the door's named ValueError."""
    with pytest.raises(ValueError, match="Config: expected a JSON object"):
        Config.from_dict([1, 2, 3])
    with pytest.raises(ValueError, match=r"Config\.settings"):
        Config.from_dict({"settings": 5})
    with pytest.raises(ValueError, match=r"Config\.backends:"):
        Config.from_dict({"backends": 5})
    with pytest.raises(ValueError, match=r"Config\.backends\[0\]"):
        Config.from_dict({"backends": ["oops"]})
    with pytest.raises(ValueError, match=r"Config\.backends\[0\]"):
        Config.from_dict({"backends": [{"id": "a", "name": "A"}]})
    # null means unset, not an error - same policy as the backend
    # auto fields: defaults load, nothing crashes.
    cfg = Config.from_dict({"settings": None, "backends": None})
    assert cfg.settings.listen_port == 4010
    assert cfg.backends == []


# ---------- login_required (open admin by default) ----------

def test_login_required_defaults_false():
    """The requested default: no parameter set => edits need no password."""
    assert Settings().login_required is False
    cfg = Config.from_dict({"settings": {}})
    assert cfg.settings.login_required is False
    # a hand-edited file may carry the string forms like any other bool
    assert Config.from_dict(
        {"settings": {"login_required": "true"}}).settings.login_required is True
    assert Config.from_dict(
        {"settings": {"login_required": "false"}}).settings.login_required is False


def test_login_required_env_override(monkeypatch):
    """WP_LOGIN_REQUIRED (compose surface) wins over config.json; empty
    means unset; a typo'd value refuses to start instead of guessing."""
    monkeypatch.delenv("WP_LOGIN_REQUIRED", raising=False)
    cfg = Config.from_dict({"settings": {"login_required": True}})
    assert cfg.apply_env_overrides() is None          # env silent: file stands
    assert cfg.settings.login_required is True

    monkeypatch.setenv("WP_LOGIN_REQUIRED", "false")
    note = cfg.apply_env_overrides()
    assert cfg.settings.login_required is False      # env wins over the file
    assert "not required" in note

    for val, want in (("1", True), ("TRUE", True), ("yes", True), ("on", True),
                      ("0", False), ("no", False), ("off", False), ("", False)):
        monkeypatch.setenv("WP_LOGIN_REQUIRED", val)
        cfg.apply_env_overrides()
        assert cfg.settings.login_required is want, val

    monkeypatch.setenv("WP_LOGIN_REQUIRED", "maybe")
    with pytest.raises(ValueError, match="WP_LOGIN_REQUIRED"):
        cfg.apply_env_overrides()


# ---------- shadow_strategies: canonical form on every door (0.8.0) ----------

def test_normalize_shadow_strategies():
    assert normalize_shadow_strategies(
        [" x ", "x", "", "  ", "round_robin", "x"]) == ["x", "round_robin"]
    assert normalize_shadow_strategies([]) == []
    # order is kept (first mention wins) - the list has meaning to humans
    assert normalize_shadow_strategies(["b", "a", "b"]) == ["b", "a"]


def test_shadow_strategies_normalized_on_load():
    """A hand-edited config.json with padding, empties or duplicates
    stores the canonical list - the file, the editor and the dashboard
    form all run the same normalization."""
    cfg = Config.from_dict({"settings": {
        "shadow_strategies": [" fixed_priority ", "", "round_robin",
                              "fixed_priority"]},
        "backends": []})
    assert cfg.settings.shadow_strategies == ["fixed_priority", "round_robin"]
    # defaults untouched, and they ARE the known-policy set
    assert Settings().shadow_strategies == list(SHADOW_STRATEGIES)


# ---------- tooltip prefs: defaults + coercion at the door (0.8.2) ----------

def test_tooltip_prefs_defaults():
    assert Settings().tooltips_enabled is True
    assert Settings().tooltip_duration_s == 10.0


def test_tooltip_prefs_coerced_on_load():
    """Hand-edited strings coerce like every other door: "false" -> bool,
    "25" -> float; garbage is refused at the door, not in the dashboard."""
    cfg = Config.from_dict({"settings": {
        "tooltips_enabled": "false", "tooltip_duration_s": "25"},
        "backends": []})
    assert cfg.settings.tooltips_enabled is False
    assert cfg.settings.tooltip_duration_s == 25.0
    with pytest.raises(ValueError):
        Settings(tooltips_enabled="maybe")
    with pytest.raises(ValueError):
        Settings(tooltip_duration_s="soon")


# ---------- Settings panel treatments + schema (dashboard metadata) ----------

def test_every_settings_field_has_exactly_one_treatment():
    """The dashboard Settings panel and the settings PATCH door are both
    derived from these sets. A field in none would ship invisible (or be
    silently rejected); a field in two would be ambiguous - the sum must
    equal the field count, which also proves disjointness."""
    names = {f.name for f in fields(Settings)}
    covered = (SETTINGS_RICH | SETTINGS_READONLY | SETTINGS_DENY
               | set(SETTINGS_UI))
    assert covered == names
    assert (len(SETTINGS_RICH) + len(SETTINGS_READONLY) + len(SETTINGS_DENY)
            + len(SETTINGS_UI)) == len(names)
    # the denylist is exactly the fields with dedicated admin flows
    assert SETTINGS_DENY == {"api_keys", "admin_password_hash"}


def test_settings_ui_schema_shape_and_order():
    """The schema the Advanced panel renders: every field carries label,
    tip, a control type, the dataclass default and the restart flag;
    section and field order survive from SETTINGS_UI."""
    schema = settings_ui_schema()
    assert schema
    seen_sections = [sec["section"] for sec in schema]
    assert seen_sections == list(dict.fromkeys(
        m["section"] for m in SETTINGS_UI.values()))
    seen = []
    for sec in schema:
        for f in sec["fields"]:
            seen.append(f["key"])
            assert f["label"] and f["tip"]
            assert f["type"] in {"bool", "int", "float", "str", "list",
                                 "object"}
            assert isinstance(f["restart"], bool)
            assert "default" in f          # reset-to-defaults anchor
    assert seen == list(SETTINGS_UI)


def test_settings_ui_types_match_dataclass_defaults():
    """The control type is inferred from the field default - a drift
    between the two would render a number box for a string key. The
    default rides along in the schema too (reset-to-defaults source of
    truth) and must be the dataclass default, not a copy."""
    types = {bool: "bool", int: "int", float: "float", str: "str",
             list: "list", dict: "object"}
    by_name = {f.name: f for f in fields(Settings)}
    for sec in settings_ui_schema():
        for f in sec["fields"]:
            fld = by_name[f["key"]]
            default = (fld.default if fld.default is not MISSING
                       else fld.default_factory())
            assert f["type"] == types[type(default)], f["key"]
            assert f["default"] == default, f["key"]


def test_settings_ui_labels_and_tips_ascii():
    """Repo rule: ASCII-only source. The schema rides JSON responses and
    the dashboard's esc() path; keep it boring."""
    for meta in SETTINGS_UI.values():
        for value in meta.values():
            if isinstance(value, str):
                value.encode("ascii")
