"""Per-key client-key management (settings.api_keys): the write-only
add/remove admin endpoints, fingerprint-based removal, and the contract
that key plaintext never rides a response.

Everything runs through the real App in a uvicorn thread; the fake engines
are real HTTP servers, so the /v1 auth door observes added and removed keys
directly (401 vs 200) - the endpoints are not tested against a mock.
"""
import hashlib
import json

from test_server import ADMIN_PW, API_KEY, H, MODEL, _client, auth, make_config
from wp.server import KEY_PLACEHOLDER, _key_fingerprint

NEW_KEY = "client-key-new-999"
NEW_KEY2 = "client-key-second-42"
SECRETO = "sk-secret-never-echo-777"


def _disk_keys(cfg_path):
    with open(cfg_path, encoding="utf-8") as f:
        return json.load(f)["settings"]["api_keys"]


# ---------- units ----------

def test_fingerprint_is_sha256_prefix_and_stable():
    fp = _key_fingerprint("abc")
    assert fp == hashlib.sha256(b"abc").hexdigest()[:8]
    assert fp == _key_fingerprint("abc")     # stable identity
    assert fp != _key_fingerprint("abd")     # ...and distinguishes keys


# ---------- add ----------

async def test_add_keys_write_only_and_live(fake_launcher, waypoint_launcher,
                                            tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/api/client-keys",
                         json={"keys": [NEW_KEY, "  " + NEW_KEY2 + "  "]})
        assert r.status_code == 200
        assert r.json() == {"ok": True, "added": 2}
        assert NEW_KEY not in r.text and NEW_KEY2 not in r.text
        # stored stripped, on disk, and enumerable by fingerprint only
        assert _disk_keys(cfg_path) == [API_KEY, NEW_KEY, NEW_KEY2]
        r = await c.get("/admin/api/client-keys")
        assert r.status_code == 200
        assert r.json() == {"keys": [_key_fingerprint(API_KEY),
                                     _key_fingerprint(NEW_KEY),
                                     _key_fingerprint(NEW_KEY2)]}
        assert NEW_KEY not in r.text
        # the new key authenticates on /v1 immediately (hot, no restart);
        # the stored key still works
        r = await c.get("/v1/models",
                        headers={"Authorization": f"Bearer {NEW_KEY}"})
        assert r.status_code == 200
        r = await c.get("/v1/models", headers=auth())
        assert r.status_code == 200
        # the event ring carries the fingerprint, never the key
        r = await c.get("/admin/api/dashboard")
        assert NEW_KEY not in r.text
        texts = " ".join(e["text"] for e in r.json()["events"])
        assert _key_fingerprint(NEW_KEY) in texts


async def test_add_validation_all_or_nothing(fake_launcher, waypoint_launcher,
                                             tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        # every bad shape is refused at the door, and NOTHING is stored -
        # a batch with one invalid element must not half-apply
        for body in ({"keys": "nope"}, {"keys": [123]},
                     {"keys": [NEW_KEY, ""]}, {"keys": ["   "]}, {}):
            r = await c.post("/admin/api/client-keys", json=body)
            assert r.status_code == 400, body
        assert _disk_keys(cfg_path) == [API_KEY]
        # an empty list is a valid no-op
        r = await c.post("/admin/api/client-keys", json={"keys": []})
        assert r.status_code == 200
        assert r.json() == {"ok": True, "added": 0}


async def test_add_dedupes_within_batch_and_vs_stored(fake_launcher,
                                                      waypoint_launcher,
                                                      tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/api/client-keys",
                         json={"keys": [NEW_KEY, NEW_KEY, API_KEY]})
        assert r.status_code == 200
        # only the genuinely new key counts: the batch duplicate and the
        # already-stored key are both skipped
        assert r.json()["added"] == 1
        assert _disk_keys(cfg_path) == [API_KEY, NEW_KEY]
        # re-adding: ok, nothing stored twice, no file churn
        r = await c.post("/admin/api/client-keys", json={"keys": [NEW_KEY]})
        assert r.status_code == 200
        assert r.json() == {"ok": True, "added": 0}
        assert _disk_keys(cfg_path) == [API_KEY, NEW_KEY]


# ---------- remove ----------

async def test_remove_key_by_fingerprint(fake_launcher, waypoint_launcher,
                                         tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/api/client-keys", json={"keys": [NEW_KEY]})
        assert r.status_code == 200
        fp = _key_fingerprint(NEW_KEY)
        r = await c.delete(f"/admin/api/client-keys/{fp}")
        assert r.status_code == 200
        assert r.json() == {"ok": True, "removed": 1}
        assert NEW_KEY not in r.text
        assert _disk_keys(cfg_path) == [API_KEY]
        # the removed key is rejected by /v1 at once; the others still work
        r = await c.get("/v1/models",
                        headers={"Authorization": f"Bearer {NEW_KEY}"})
        assert r.status_code == 401
        r = await c.get("/v1/models", headers=auth())
        assert r.status_code == 200
        # removing it again: 404, not a silent no-op
        r = await c.delete(f"/admin/api/client-keys/{fp}")
        assert r.status_code == 404


async def test_remove_rejects_malformed_and_unknown(fake_launcher,
                                                    waypoint_launcher,
                                                    tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        # not the fingerprint shape: malformed -> 400, nothing removed
        for bad in ("xyz", "abc", "0x12345", NEW_KEY):
            r = await c.delete(f"/admin/api/client-keys/{bad}")
            assert r.status_code == 400, bad
        # well-formed but unknown -> 404
        r = await c.delete("/admin/api/client-keys/" + "0" * 8)
        assert r.status_code == 404
        assert _disk_keys(cfg_path) == [API_KEY]


# ---------- the write-only contract ----------

async def test_plaintext_never_in_any_response(fake_launcher, waypoint_launcher,
                                               tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/api/client-keys", json={"keys": [SECRETO]})
        assert r.status_code == 200
        assert SECRETO not in r.text
        # every read door, public and admin: no plaintext anywhere
        for path in ("/admin/api/client-keys", "/admin/api/config",
                     "/admin/api/dashboard", "/admin/api/overview",
                     "/admin/api/backends", "/_view", "/_status"):
            r = await c.get(path)
            assert r.status_code == 200, path
            assert SECRETO not in r.text, path
        # the editor still collapses the list to the placeholder
        editor = (await c.get("/admin/api/config")).json()["config"]
        assert KEY_PLACEHOLDER in editor
        assert SECRETO not in editor


# ---------- auth enforcement on the new routes ----------

async def test_login_required_enforces_session_and_csrf(fake_launcher,
                                                        waypoint_launcher,
                                                        tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], login_required=True)
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        # no session: reads AND writes are refused (same rule as every
        # other /admin/api route)
        assert (await c.get("/admin/api/client-keys")).status_code == 401
        r = await c.post("/admin/api/client-keys", json={"keys": [NEW_KEY]})
        assert r.status_code == 401
        r = await c.delete(f"/admin/api/client-keys/{_key_fingerprint(API_KEY)}")
        assert r.status_code == 401
        # sign in: reads open up, mutations still need the CSRF header
        r = await c.post("/admin/login", json={"password": ADMIN_PW})
        assert r.status_code == 200
        csrf = r.json()["csrf"]
        assert (await c.get("/admin/api/client-keys")).status_code == 200
        r = await c.post("/admin/api/client-keys", json={"keys": [NEW_KEY]})
        assert r.status_code == 403
        r = await c.delete(f"/admin/api/client-keys/{_key_fingerprint(API_KEY)}")
        assert r.status_code == 403
        # with the token: both work
        r = await c.post("/admin/api/client-keys", json={"keys": [NEW_KEY]},
                         headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        r = await c.delete(f"/admin/api/client-keys/{_key_fingerprint(NEW_KEY)}",
                           headers={"X-CSRF-Token": csrf})
        assert r.status_code == 200
        assert r.json()["removed"] == 1


async def test_open_mode_allows_anonymous_management(fake_launcher,
                                                     waypoint_launcher,
                                                     tmp_path):
    """login_required=false (the default): the admin API is open, so the
    new routes follow the same rule - no session, no CSRF needed."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/api/client-keys", json={"keys": [NEW_KEY]})
        assert r.status_code == 200
        r = await c.delete(f"/admin/api/client-keys/{_key_fingerprint(NEW_KEY)}")
        assert r.status_code == 200
        assert r.json()["removed"] == 1
        assert _disk_keys(cfg_path) == [API_KEY]


# ---------- editor compatibility ----------

async def test_editor_placeholder_roundtrip_after_endpoint_add(
        fake_launcher, waypoint_launcher, tmp_path):
    """Keys added through the new endpoints land in config.json like any
    other edit: the editor's GET redacts them, and saving the redacted text
    back restores the whole stored list (the 0.8.6 contract, unchanged)."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)])
    cfg_path = str(tmp_path / "config.json")
    cfg.save(cfg_path)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)

    async with _client(base) as c:
        r = await c.post("/admin/api/client-keys", json={"keys": [NEW_KEY]})
        assert r.status_code == 200
        text = (await c.get("/admin/api/config")).json()["config"]
        assert KEY_PLACEHOLDER in text
        assert NEW_KEY not in text
        # save the redacted text back: the placeholder restores the live list
        r = await c.post("/admin/api/config", json={"config": text})
        assert r.status_code == 200
        assert _disk_keys(cfg_path) == [API_KEY, NEW_KEY]