"""0.8.6 key/URL tie rule: a stored engine key must not ride an edit to a
different URL without a fresh declaration or an authenticated confirm -
across the backend PATCH form, the config editor, and test-connection.
Plus the editor's key redaction (GET) and restore-on-save (POST).

Everything runs through the real App in a uvicorn thread; the fake engines
are real HTTP servers, so the withheld-key probe in test-connection is
observed by the engine itself: a keyless probe against a keyed engine is
rejected (401), one carrying the key passes (200)."""
import json

from test_server import ADMIN_PW, API_KEY, H, MODEL, _client, make_config
from wp.server import KEY_PLACEHOLDER


def _bk(cfg, bid):
    return next(b for b in cfg.backends if b.id == bid)


def _write_cfg(path, cfg):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)


# ---------- PATCH: the tie rule ----------

async def test_patch_url_change_with_stored_key_blocked(
        fake_launcher, waypoint_launcher, tmp_path):
    """New base_url + no key action: refused with the tie-rule code, nothing
    mutated (the gate runs before the apply loop). A different typed key IS
    a fresh declaration; edits that keep the URL are untouched by the rule."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    _bk(cfg, "a").api_key = "sk-stored"
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1"})
        assert r.status_code == 400
        assert r.json()["code"] == "key_source_confirmation_required"
        b = _bk(appobj.config, "a")
        assert b.base_url == a.base_url + "/v1" and b.api_key == "sk-stored"

        # same URL, other fields: not the rule's business
        r = await c.patch("/admin/api/backends/a", json={"slots": 2})
        assert r.status_code == 200

        # a different typed key re-declares the credential: allowed
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1",
                                "api_key": "sk-new"})
        assert r.status_code == 200
        b = _bk(appobj.config, "a")
        assert b.base_url == "http://gpu-box-2:9/v1" and b.api_key == "sk-new"


async def test_patch_typed_equal_key_is_not_a_declaration(
        fake_launcher, waypoint_launcher, tmp_path):
    """Typing the stored key back does not count as re-declaring it - the
    dashboard form pre-fills nothing, but an API caller might replay it.
    An explicit clear (api_key: "") removes the key and is always allowed."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    _bk(cfg, "a").api_key = "sk-stored"
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1",
                                "api_key": "sk-stored"})
        assert r.status_code == 400
        assert r.json()["code"] == "key_source_confirmation_required"

        # explicit clear: nothing left to move -> allowed
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1",
                                "api_key": ""})
        assert r.status_code == 200
        b = _bk(appobj.config, "a")
        assert b.base_url == "http://gpu-box-2:9/v1" and b.api_key == ""


async def test_patch_env_key_unchanged_is_not_a_declaration(
        fake_launcher, waypoint_launcher, tmp_path, monkeypatch):
    """The dashboard form always submits the stored api_key_env name, so an
    unchanged env name is NOT a re-declaration - the exact form payload
    (env name resubmitted + new URL) must be refused. A DIFFERENT env name
    is a declaration. An env name that resolves to nothing moves no key."""
    monkeypatch.setenv("WP_TIE_ENV_KEY", "sk-env")
    a = fake_launcher()
    cfg = make_config([H("a", a, 100), H("b", a, 100)])
    _bk(cfg, "a").api_key_env = "WP_TIE_ENV_KEY"
    _bk(cfg, "b").api_key_env = "WP_TIE_UNSET"    # resolves to nothing
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        # exact dashboard form payload: env name unchanged, URL changed
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1",
                                "api_key_env": "WP_TIE_ENV_KEY"})
        assert r.status_code == 400
        assert r.json()["code"] == "key_source_confirmation_required"
        # env-only form (name absent -> stored name kept): same story
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1"})
        assert r.status_code == 400

        # a different env name re-declares the source: allowed
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1",
                                "api_key_env": "WP_TIE_OTHER"})
        assert r.status_code == 200
        b = _bk(appobj.config, "a")
        assert b.base_url == "http://gpu-box-2:9/v1"
        assert b.api_key_env == "WP_TIE_OTHER"

        # env name that resolves to nothing: no key moves, rule stands down
        r = await c.patch("/admin/api/backends/b",
                          json={"base_url": "http://gpu-box-2:9/v1",
                                "api_key_env": "WP_TIE_UNSET"})
        assert r.status_code == 200


async def test_patch_url_normalization_and_exempt_fields(
        fake_launcher, waypoint_launcher, tmp_path):
    """'URL changed' compares normalized values: a trailing slash or stray
    whitespace is the same place. temp_url carries the Bearer too, so a
    change there is a URL change; health_url is probed keyless and exempt."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    _bk(cfg, "a").api_key = "sk-stored"
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        # same URL after normalization (trailing slash): allowed
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": a.base_url + "/v1/",
                                "slots": 3})
        assert r.status_code == 200

        # temp_url moves the Bearer target: refused
        r = await c.patch("/admin/api/backends/a",
                          json={"temp_url": "http://gpu-box-2:9/metrics"})
        assert r.status_code == 400
        assert r.json()["code"] == "key_source_confirmation_required"

        # health_url is exempt (never carries a key)
        r = await c.patch("/admin/api/backends/a",
                          json={"health_url": "http://gpu-box-2:9/health"})
        assert r.status_code == 200


async def test_patch_confirm_flag_ignored_without_session(
        fake_launcher, waypoint_launcher, tmp_path):
    """Owner's gate test: login OFF (open mode), no session, and the request
    still claims confirm_key_source - the server must IGNORE the flag,
    refuse, and mutate nothing (memory or file)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    _bk(cfg, "a").api_key = "sk-stored"
    path = str(tmp_path / "config.json")
    _write_cfg(path, cfg)
    with open(path, encoding="utf-8") as f:
        before = f.read()
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)
    async with _client(base) as c:
        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": "http://gpu-box-2:9/v1",
                                "confirm_key_source": True})
        assert r.status_code == 400
        body = r.json()
        assert body["code"] == "key_source_confirmation_required"
        # the refusal points at the ways out, session included
        assert "Sign in" in body["error"]
        b = _bk(appobj.config, "a")
        assert b.base_url == a.base_url + "/v1" and b.api_key == "sk-stored"
        with open(path, encoding="utf-8") as f:
            assert f.read() == before


async def test_patch_confirm_with_session_moves_key(
        fake_launcher, waypoint_launcher, tmp_path):
    """Signed in (valid session + CSRF), the confirm flag works: the move
    is allowed and the stored key stays with the backend. Without the
    flag the same signed-in edit is still refused."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], login_required=True)
    _bk(cfg, "a").api_key = "sk-stored"
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}
        new_url = "http://gpu-box-2:9/v1"

        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": new_url}, headers=hdrs)
        assert r.status_code == 400
        assert "Confirm" in r.json()["error"]

        r = await c.patch("/admin/api/backends/a",
                          json={"base_url": new_url,
                                "confirm_key_source": True}, headers=hdrs)
        assert r.status_code == 200
        b = _bk(appobj.config, "a")
        assert b.base_url == new_url and b.api_key == "sk-stored"


# ---------- editor: redaction (GET) ----------

async def test_editor_get_redacts_keys(fake_launcher, waypoint_launcher,
                                       tmp_path):
    """The editor view carries no key material: backend literals become the
    placeholder, the client-keys list collapses to the placeholder alone."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], api_keys=[API_KEY, "sk-client-2"])
    _bk(cfg, "a").api_key = "sk-literal"
    base, _ = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                str(tmp_path / "config.json"))
    async with _client(base) as c:
        text = (await c.get("/admin/api/config")).json()["config"]
        for secret in ("sk-literal", "sk-client-2", API_KEY):
            assert secret not in text
        d = json.loads(text)
        assert d["backends"][0]["api_key"] == KEY_PLACEHOLDER
        assert d["settings"]["api_keys"] == [KEY_PLACEHOLDER]


async def test_editor_get_keyless_file_verbatim(fake_launcher,
                                                waypoint_launcher, tmp_path):
    """Nothing to redact: the file comes back byte-for-byte, so the common
    keyless round-trip keeps the operator's formatting."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], api_keys=[])
    path = str(tmp_path / "config.json")
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(cfg.to_dict(), indent=4))   # non-canonical on purpose
    base, _ = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)
    async with _client(base) as c:
        text = (await c.get("/admin/api/config")).json()["config"]
        with open(path, encoding="utf-8") as f:
            assert text == f.read()


# ---------- editor: restore-on-save (POST) ----------

async def test_editor_post_restores_keys_on_save(
        fake_launcher, waypoint_launcher, tmp_path):
    """A save of the redacted view restores the stored keys (backend by id,
    client keys as a whole list) and writes them back - the placeholder
    string itself never reaches the file."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], api_keys=[API_KEY, "sk-client-2"])
    _bk(cfg, "a").api_key = "sk-literal"
    path = str(tmp_path / "config.json")
    _write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)
    async with _client(base) as c:
        text = (await c.get("/admin/api/config")).json()["config"]
        d = json.loads(text)
        d["settings"]["probe_interval_s"] = 1.5      # unrelated edit
        r = await c.post("/admin/api/config",
                         json={"config": json.dumps(d, indent=2)})
        assert r.status_code == 200 and r.json()["ok"] is True
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        assert KEY_PLACEHOLDER not in raw
        on_disk = json.loads(raw)
        assert on_disk["backends"][0]["api_key"] == "sk-literal"
        assert on_disk["settings"]["api_keys"] == [API_KEY, "sk-client-2"]
        # the edit applied to the running gateway too
        assert appobj.config.settings.probe_interval_s == 1.5


async def test_editor_post_unmatched_placeholder_rejected(
        fake_launcher, waypoint_launcher, tmp_path):
    """A placeholder that matches no saved key rejects the save - unknown
    backend id, keyless backend, mixed client-keys list, or no stored client
    keys. Nothing is written in any of those cases."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])          # default client keys, no literal
    path = str(tmp_path / "config.json")
    _write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)
    async with _client(base) as c:
        text = (await c.get("/admin/api/config")).json()["config"]
        d = json.loads(text)

        # placeholder on a backend that has no stored key
        bad = json.loads(text)
        bad["backends"][0]["api_key"] = KEY_PLACEHOLDER
        r = await c.post("/admin/api/config", json={"config": json.dumps(bad)})
        assert r.status_code == 400
        assert KEY_PLACEHOLDER in r.json()["error"] or "placeholder" in r.json()["error"]
        with open(path, encoding="utf-8") as f:
            assert KEY_PLACEHOLDER not in f.read()

        # placeholder naming an unknown backend id
        bad = json.loads(text)
        bad["backends"].append({"id": "ghost", "name": "ghost",
                                "base_url": "http://gpu-box-9:9/v1",
                                "models": [MODEL], "api_key": KEY_PLACEHOLDER})
        r = await c.post("/admin/api/config", json={"config": json.dumps(bad)})
        assert r.status_code == 400
        assert "ghost" in r.json()["error"]

        # client-keys sentinel mixed with other entries
        bad = json.loads(text)
        bad["settings"]["api_keys"] = [KEY_PLACEHOLDER, "sk-extra"]
        r = await c.post("/admin/api/config", json={"config": json.dumps(bad)})
        assert r.status_code == 400
        assert "only entry" in r.json()["error"]

        # nothing mutated by any of the above
        b = _bk(appobj.config, "a")
        assert b.base_url == a.base_url + "/v1"


async def test_editor_confirm_list_ignored_without_session(
        fake_launcher, waypoint_launcher, tmp_path):
    """Open mode, no session: the editor's confirm_key_source id list is
    ignored like the PATCH flag - a keyless move is refused and names the
    offending backends."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    _bk(cfg, "a").api_key = "sk-stored"
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    async with _client(base) as c:
        text = (await c.get("/admin/api/config")).json()["config"]
        d = json.loads(text)
        d["backends"][0]["base_url"] = "http://gpu-box-2:9/v1"
        r = await c.post("/admin/api/config",
                         json={"config": json.dumps(d, indent=2),
                               "confirm_key_source": ["a"]})
        assert r.status_code == 400
        body = r.json()
        assert body["code"] == "key_source_confirmation_required"
        assert body["backends"] == ["a"]
        assert _bk(appobj.config, "a").base_url == a.base_url + "/v1"


async def test_editor_tie_rule_and_confirm_list(
        fake_launcher, waypoint_launcher, tmp_path):
    """Editor tie rule: moving a keyed backend's URL is refused with the
    offending ids listed; a signed-in confirm list allows exactly those
    moves and the stored keys are restored into the file."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], login_required=True)
    _bk(cfg, "a").api_key = "sk-stored"
    path = str(tmp_path / "config.json")
    _write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)
    async with _client(base) as c:
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        hdrs = {"X-CSRF-Token": r.json()["csrf"]}
        text = (await c.get("/admin/api/config")).json()["config"]
        d = json.loads(text)
        new_url = "http://gpu-box-2:9/v1"
        d["backends"][0]["base_url"] = new_url     # placeholder key kept

        r = await c.post("/admin/api/config",
                         json={"config": json.dumps(d, indent=2)},
                         headers=hdrs)
        assert r.status_code == 400
        body = r.json()
        assert body["code"] == "key_source_confirmation_required"
        assert body["backends"] == ["a"]
        assert _bk(appobj.config, "a").base_url == a.base_url + "/v1"

        # signed-in confirm list: the move is allowed, keys restored on save
        r = await c.post("/admin/api/config",
                         json={"config": json.dumps(d, indent=2),
                               "confirm_key_source": ["a"]},
                         headers=hdrs)
        assert r.status_code == 200
        b = _bk(appobj.config, "a")
        assert b.base_url == new_url and b.api_key == "sk-stored"
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        assert KEY_PLACEHOLDER not in raw
        assert json.loads(raw)["backends"][0]["api_key"] == "sk-stored"


# ---------- test-connection: withheld stored key ----------

async def test_test_connection_withholds_stored_key_on_url_change(
        fake_launcher, waypoint_launcher, tmp_path):
    """Blank key field + a base_url that is NOT the stored backend's: the
    stored key is withheld (probe runs keyless) and the response says so -
    the UI must never report 'no key required' for an untested URL. Both
    engines are keyed with the SAME key, so the engine's verdict proves
    what was sent: keyless -> 401, carrying the key -> 200. A typed key
    always wins over the withholding."""
    a = fake_launcher(api_key="shared-key")
    b = fake_launcher(api_key="shared-key")
    cfg = make_config([H("a", a, 100)])
    _bk(cfg, "a").api_key = "shared-key"
    base, _ = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                str(tmp_path / "config.json"))
    async with _client(base) as c:
        # same URL: the stored-key fallback still applies
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": a.base_url + "/v1",
                               "backend_id": "a"})
        body = r.json()
        assert body["auth"]["key_sent"] is True
        assert body["auth"]["stored_key_withheld"] is False
        assert body["auth"]["ok"] is True
        assert "note" not in body

        # different URL: stored key withheld -> keyless probe -> 401
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": b.base_url + "/v1",
                               "backend_id": "a"})
        body = r.json()
        assert body["ok"] is True                    # /health stays open
        au = body["auth"]
        assert au["stored_key_withheld"] is True
        assert au["key_sent"] is False
        assert au["ok"] is False and au["status_code"] == 401
        assert "withheld" in body["note"]

        # typed key wins even on the new URL
        r = await c.post("/admin/api/test-connection",
                         json={"base_url": b.base_url + "/v1",
                               "backend_id": "a", "api_key": "shared-key"})
        body = r.json()
        assert body["auth"]["stored_key_withheld"] is False
        assert body["auth"]["key_sent"] is True
        assert body["auth"]["ok"] is True
        assert "note" not in body