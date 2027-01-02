"""0.8.0 hot config reload: edit config.json on disk and the RUNNING gateway
applies it within one poll interval - no restart - plus the admin editor
endpoints. Everything runs through the real App in a uvicorn thread, so the
watcher task, the file byte-tracking and the component refresh are exercised
exactly as they run in production."""
import asyncio
import json
import logging

import httpx

from test_server import API_KEY, MODEL, H, _client, _wait_until, make_config

from wp.backends import Prober
from wp.server import KEY_PLACEHOLDER


def write_cfg(path, cfg):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)


def mutate_cfg_file(path, fn):
    """Read the file, hand the dict to fn, write it back."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    fn(d)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


# ---------- unit: Prober.reconfigure ----------

def test_prober_reconfigure_recomputes_derived_state():
    p = Prober({}, strikes=2)
    assert p.fail_cap == 99              # max(99, strikes + 1)
    p._client = httpx.AsyncClient(timeout=0.5)
    p.reconfigure(strikes=200, interval=1.5, timeout=2.0, idle_interval=3.0)
    assert p.fail_cap == 201 and p.strikes == 200
    assert p.interval == 1.5 and p.idle_interval == 3.0
    assert p.timeout == 2.0
    assert p._client.timeout.connect == 2.0   # client timeout follows
    # a cadence change clears deadlines paced with the old values
    p._next = {"a": 123.0}
    p.reconfigure(interval=0.5)
    assert p._next == {}


# ---------- watcher: settings + component knobs ----------

async def test_settings_and_knobs_apply_without_restart(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    def edit(d):
        d["settings"]["probe_interval_s"] = 0.9
        d["settings"]["queue_max_wait_s"] = 45.0
        d["settings"]["default_model"] = "other-model"
    mutate_cfg_file(path, edit)

    assert await _wait_until(
        lambda: appobj.config.settings.probe_interval_s == 0.9, 2.0)
    # not just the dataclass: the copied component knobs refresh too
    assert appobj.prober.interval == 0.9
    assert appobj.router.max_queue_wait == 45.0
    assert appobj.config.settings.default_model == "other-model"
    # the gateway tracks the file it just applied
    with open(path, "rb") as f:
        assert f.read() == appobj._file_bytes


# ---------- watcher: backend add / remove / edit ----------

async def test_backend_add_and_remove_apply_without_restart(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    def add(d):
        d["backends"].append({"id": "b", "name": "b",
                              "base_url": "http://b.test/v1",
                              "models": [MODEL], "slots": 1})
    mutate_cfg_file(path, add)
    assert await _wait_until(lambda: "b" in appobj.states, 2.0)
    assert appobj.config.backend("b") is not None
    texts = [e["text"] for e in appobj.events.recent(100)]
    assert any("backend added: b" in t for t in texts)

    def drop(d):
        d["backends"] = [b for b in d["backends"] if b["id"] != "b"]
    mutate_cfg_file(path, drop)
    assert await _wait_until(lambda: "b" not in appobj.states, 2.0)
    texts = [e["text"] for e in appobj.events.recent(100)]
    assert any("backend deleted: b" in t for t in texts)
    # no orphan learned stats or detected facts (DELETE-route parity)
    assert appobj.detected.facts_for("b") == {}


async def test_backend_edit_swaps_config_keeps_runtime(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    st = appobj.states["a"]

    def edit(d):
        for b in d["backends"]:
            if b["id"] == "a":
                b["seed_decode_tps"] = 250.0
                b["slots"] = 2
    mutate_cfg_file(path, edit)

    assert await _wait_until(lambda: st.backend.seed_decode_tps == 250.0, 2.0)
    # the SAME BackendState survived the swap - runtime (probe history,
    # in-flight handles, detected facts) is never thrown away by an edit.
    # (Individual probe fields may have moved since: a success probe in
    # the window resets failures; identity is what reload guarantees.)
    assert appobj.states["a"] is st
    assert st.backend is appobj.config.backends[0]
    assert st.backend.slots == 2


async def test_hot_reload_seed_edit_reseeds_divergence_latch(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.8.17: a seed edit through the hot config-reload door re-evaluates
    the divergence latch (Learner.reseed) - same observation-free path as
    the admin PATCH door, reached by editing config.json on disk."""
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    # latch the dashboard tag: learned ~4008 tok/s against seed 10
    appobj.learner.record_request("a", prompt_tokens=1000, output_tokens=100,
                                  prefill_s=0.05, decode_s=0.32,
                                  seed_prefill_tps=10.0)
    assert appobj.learner.snapshot()["a"]["seed_divergence"]

    def edit(d):
        for b in d["backends"]:
            if b["id"] == "a":
                b["seed_prefill_tps"] = 4000.0
    mutate_cfg_file(path, edit)
    # the watcher applies the edit AND pops the latch in the same pass
    assert await _wait_until(
        lambda: appobj.learner.snapshot()["a"]["seed_divergence"] == [], 2.0)
    assert appobj.config.backend("a").seed_prefill_tps == 4000.0


# ---------- watcher: bad files ----------

async def test_malformed_file_warns_once_and_keeps_running(
        fake_launcher, waypoint_launcher, tmp_path, caplog):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    with caplog.at_level(logging.WARNING, logger="waypoint"):
        # bad JSON: several poll cycles over the SAME bytes must warn once
        with open(path, "w", encoding="utf-8") as f:
            f.write("{ not json")
        await asyncio.sleep(0.4)
        assert appobj.config.settings.probe_interval_s == 0.3
        warns = [r for r in caplog.records if "not applied" in r.getMessage()]
        assert len(warns) == 1

        # valid JSON, wrong structure: same one-warning-per-content rule
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"settings": 5}')
        await asyncio.sleep(0.4)
        warns = [r for r in caplog.records if "not applied" in r.getMessage()]
        assert len(warns) == 2

        # fixing it applies - the bad episodes claimed their bytes already
        write_cfg(path, cfg)
        mutate_cfg_file(path,
                        lambda d: d["settings"].update(probe_interval_s=0.7))
        assert await _wait_until(
            lambda: appobj.config.settings.probe_interval_s == 0.7, 2.0)


# ---------- watcher: off + env overrides ----------

async def test_watch_zero_needs_a_restart(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.0)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    mutate_cfg_file(path,
                    lambda d: d["settings"].update(probe_interval_s=0.9))
    await asyncio.sleep(0.4)
    assert appobj.config.settings.probe_interval_s == 0.3
    assert appobj._watch_task is None


async def test_env_override_reasserts_on_every_reload(
        fake_launcher, waypoint_launcher, tmp_path, monkeypatch):
    monkeypatch.setenv("WP_LOGIN_REQUIRED", "true")
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)                    # file says login_required=false
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    mutate_cfg_file(path,
                    lambda d: d["settings"].update(probe_interval_s=0.9))
    assert await _wait_until(
        lambda: appobj.config.settings.probe_interval_s == 0.9, 2.0)
    # the deployment surface wins over the file, exactly like at startup
    assert appobj.config.settings.login_required is True


# ---------- watcher: listen address ----------

async def test_listen_change_applies_with_rebind_warning(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    mutate_cfg_file(path,
                    lambda d: d["settings"].update(listen_port=4099))
    assert await _wait_until(
        lambda: appobj.config.settings.listen_port == 4099, 2.0)
    texts = [e["text"] for e in appobj.events.recent(100)]
    assert any("restart to rebind" in t for t in texts)


# ---------- dashboard saves are byte-tracked no-ops ----------

async def test_dashboard_save_does_not_retrigger_reload(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    async with _client(base) as c:
        r = await c.patch("/admin/api/settings",
                          json={"default_model": "other-model"})
    assert r.status_code == 200
    # the PATCH wrote the file AND byte-tracked it: the watcher must not
    # apply the same content a second time
    await asyncio.sleep(0.4)
    texts = [e["text"] for e in appobj.events.recent(100)]
    assert [t for t in texts if "settings changed" in t] == \
        ["settings changed (default_model)"]
    assert appobj.config.settings.default_model == "other-model"


# ---------- editor endpoints ----------

async def test_editor_get_post_roundtrip(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.1)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)

    async with _client(base) as c:
        r = await c.get("/admin/api/config")
        assert r.status_code == 200
        text = r.json()["config"]
        assert json.loads(text)["settings"]["default_model"] == MODEL
        # 0.8.6: the view is redacted - client keys arrive as the placeholder
        d = json.loads(text)
        assert d["settings"]["api_keys"] == [KEY_PLACEHOLDER]
        assert API_KEY not in text

        # valid edit: applied immediately; the placeholder is restored on
        # save, so the file gets canonical JSON with the real keys back
        d["settings"]["probe_interval_s"] = 0.9
        r = await c.post("/admin/api/config",
                         json={"config": json.dumps(d, indent=2)})
        assert r.status_code == 200 and r.json()["ok"] is True
        assert "probe_interval_s" in r.json()["summary"]
        assert appobj.config.settings.probe_interval_s == 0.9
        expected = json.loads(json.dumps(d))
        expected["settings"]["api_keys"] = [API_KEY]
        with open(path, encoding="utf-8") as f:
            assert f.read() == json.dumps(expected, indent=2)

        # malformed JSON -> clean 400, nothing applied or written
        r = await c.post("/admin/api/config", json={"config": "{oops"})
        assert r.status_code == 400
        # valid JSON, wrong structure -> 400 naming the problem
        r = await c.post("/admin/api/config",
                         json={"config": '{"settings": 5}'})
        assert r.status_code == 400
        # not a string at all -> 400
        r = await c.post("/admin/api/config", json={"config": 5})
        assert r.status_code == 400
        # the file still holds the last good save
        with open(path, encoding="utf-8") as f:
            assert f.read() == json.dumps(expected, indent=2)


async def test_editor_applies_with_watch_off_and_can_turn_it_on(
        fake_launcher, waypoint_launcher, tmp_path):
    a = fake_launcher()
    cfg = make_config([H("a", a, 100)], config_watch_s=0.0)
    path = str(tmp_path / "config.json")
    write_cfg(path, cfg)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), path)
    assert appobj._watch_task is None

    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["settings"]["probe_interval_s"] = 0.9
    d["settings"]["config_watch_s"] = 0.5      # the POST turns the watch on
    async with _client(base) as c:
        r = await c.post("/admin/api/config",
                         json={"config": json.dumps(d, indent=2)})
    assert r.status_code == 200
    assert appobj.config.settings.probe_interval_s == 0.9
    # _apply_config matched the poller to the new knob: it is now live
    assert appobj._watch_task is not None and not appobj._watch_task.done()
