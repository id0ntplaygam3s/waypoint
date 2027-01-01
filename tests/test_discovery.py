"""Auto-discovery (wp/discovery.py): the Detected store (persistence,
cleaning, live view), the verified /props + /v1/models parsers, and the
Discoverer's non-waking skip rules - against real fake engines over
local HTTP.

Non-waking contract (verified against stock llama.cpp b13595, 2026-12):
metadata endpoints answer from cached metadata while the model sleeps and
answer 503 mid-load; discovery skips any non-200 cycle silently.
"""
import asyncio
import sqlite3
import time

from conftest import mk_state
from wp.backends import State
from wp.config import AUTO_FIELDS
from wp.discovery import (Detected, Discoverer, FamilyWatch, parse_models,
                          parse_props)


# ---------- parsers (shapes verified against llama.cpp b13595) ----------

def test_parse_props_verified_shape():
    body = {"total_slots": 4,
            "modalities": {"vision": True, "video": False, "audio": False},
            "default_generation_settings": {"n_ctx": 8192}}
    assert parse_props(body) == {"slots": 4, "vision": True, "max_context": 8192}


def test_parse_props_missing_or_garbage():
    assert parse_props({}) == {}
    assert parse_props(None) == {}
    # bools are not ints here, zero context is not a window
    assert parse_props({"total_slots": True, "modalities": "vision",
                        "default_generation_settings": {"n_ctx": 0}}) == {}


def test_parse_models_llama_shape():
    body = {"data": [{"id": "qwen2-vl",
                      "architecture": {"input_modalities": ["text", "image"]},
                      "meta": {"n_ctx": 32768}}]}
    assert parse_models(body) == {"models": ["qwen2-vl"], "vision": True,
                                  "max_context": 32768}


def test_parse_models_generic_and_legacy():
    # generic OpenAI shim: context_length, no modality info
    body = {"data": [{"id": "gpt-oss", "context_length": 4096}]}
    assert parse_models(body) == {"models": ["gpt-oss"], "max_context": 4096}
    # legacy "models" key (llama.cpp fills both; data wins, models is fallback)
    assert parse_models({"models": [{"id": "m1"}]}) == {"models": ["m1"]}
    assert parse_models({"data": "junk"}) == {}
    # text-only: vision is reported False, not skipped
    body = {"data": [{"id": "m", "architecture": {"input_modalities": ["text"]}}]}
    assert parse_models(body) == {"models": ["m"], "vision": False}


def test_parse_models_takes_max_context():
    body = {"data": [{"id": "a", "meta": {"n_ctx": 4096}},
                     {"id": "b", "context_length": 8192}]}
    assert parse_models(body)["max_context"] == 8192


# ---------- Detected store ----------

def test_detected_roundtrip_and_purge(tmp_path):
    db = str(tmp_path / "detected.db")
    d = Detected(db)
    assert d.update("a", {"vision": True, "max_context": 8192, "junk": 1}) is True
    got = d.get("a")
    assert got["vision"] is True and got["max_context"] == 8192
    assert "junk" not in got                    # only AUTO fields accepted
    # garbage values are dropped, not stored
    assert d.update("a", {"max_context": -5, "vision": "yes", "slots": 0}) is False
    # unchanged facts => no write, False back
    assert d.update("a", {"vision": True}) is False
    d.close()
    # persists across restarts
    d2 = Detected(db)
    g = d2.get("a")
    assert g["vision"] is True and g["max_context"] == 8192
    assert d2.purge("a") is True
    assert d2.get("a") == {}
    assert d2.purge("a") is False               # nothing left to forget
    d2.close()


def test_facts_for_is_live_view(tmp_path):
    """BackendState.detected is the store's OWN dict: update() through the
    store is immediately visible through the state's reference (zero sync)."""
    d = Detected(str(tmp_path / "d.db"))
    view = d.facts_for("a")
    d.update("a", {"slots": 2})
    assert view["slots"] == 2
    assert d.facts_for("a") is view             # same object every time
    d.close()


def test_detected_family_migration_and_cleaning(tmp_path):
    """0.7.0: the family column is additive - a DB created before the
    feature keeps working untouched, and family values are cleaned like
    any other detected fact (display-only, never read by routing)."""
    db = str(tmp_path / "detected.db")
    raw = sqlite3.connect(db)
    raw.execute("CREATE TABLE detected (backend_id TEXT PRIMARY KEY, "
                "models TEXT, vision INTEGER, max_context INTEGER, "
                "slots INTEGER, idle_unload_s REAL, source TEXT, seen_at REAL)")
    raw.execute("INSERT INTO detected VALUES ('old', '[\"m\"]', 1, 4096, 2, "
                "NULL, 'props', 1.0)")
    raw.commit()
    raw.close()
    d = Detected(db)
    got = d.get("old")                       # pre-0.7.0 row loads fine
    assert got["models"] == ["m"] and got["slots"] == 2
    assert "family" not in got
    assert d.update("old", {"family": "llamacpp"}, source="props") is True
    assert d.get("old")["family"] == "llamacpp"
    # junk family values are dropped, never stored
    assert d.update("old", {"family": 123}) is False
    assert d.get("old")["family"] == "llamacpp"
    # survives a restart
    d.close()
    d2 = Detected(db)
    assert d2.get("old")["family"] == "llamacpp"
    d2.close()


# ---------- Discoverer (real HTTP against fake engines) ----------

async def _wait(pred, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        await asyncio.sleep(0.05)
    return False


async def test_discoverer_props_and_models(fake_launcher, tmp_path):
    """llama.cpp-style engine: /props supplies slots/vision/context,
    /v1/models adds the model ids; nothing else is invented."""
    h = fake_launcher(props_enabled=True, slots=2, images=True, n_ctx=8192)
    st = mk_state("a", base_url=h.base_url + "/v1")
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"a": st}, det, interval=60.0)
    disc.start()
    try:
        assert await _wait(lambda: "vision" in det.get("a")), "never detected"
        got = det.get("a")
        assert got["slots"] == 2
        assert got["vision"] is True
        assert got["max_context"] == 8192
        assert got["models"] == ["fake-model"]
        assert "props" in got["source"]
    finally:
        await disc.stop()
        det.close()


async def test_discoverer_skips_mid_load_503(fake_launcher, tmp_path):
    """Verified llama.cpp behavior: mid-load the metadata endpoints answer
    503 {"error":{"message":"Loading model"...}}. Discovery skips the
    cycle silently - no facts, no failure, no state change - and never
    polls a backend the prober already sees loading/offline."""
    import httpx
    h = fake_launcher(props_enabled=True, slots=3, n_ctx=4096)
    st = mk_state("a", base_url=h.base_url + "/v1")
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"a": st}, det, interval=60.0)

    # a backend the prober sees mid-load is not polled at all
    st.state = State.ONLINE_LOADING
    disc.start()
    try:
        await asyncio.sleep(0.3)                # a cycle definitely elapsed
        assert disc.hits.get("a", 0) == 0, "loading backend must be skipped"
        assert det.get("a") == {}
        # engine truly mid-load (state not caught up yet): both endpoints
        # answer 503 -> silent skip, no facts, state untouched
        st.state = State.ONLINE_LOADED
        async with httpx.AsyncClient(trust_env=False, timeout=5) as c:
            r = await c.post(h.base_url + "/_lever", json={"loading_s": 5})
        assert r.status_code == 200
        await disc._cycle()
        assert disc.hits.get("a", 0) >= 1       # it did poll...
        assert det.get("a") == {}, "503 must not produce facts"
        assert st.state == State.ONLINE_LOADED, "503 must not change state"
    finally:
        await disc.stop()
        det.close()


async def test_discoverer_404_props_falls_back_to_models(fake_launcher, tmp_path):
    """A non-llama.cpp engine (no /props, 404) still yields /v1/models
    facts; the missing endpoint is ignored silently."""
    h = fake_launcher()                          # props disabled -> 404
    st = mk_state("a", base_url=h.base_url + "/v1")
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"a": st}, det, interval=60.0)
    disc.start()
    try:
        assert await _wait(lambda: "models" in det.get("a"))
        got = det.get("a")
        assert got["models"] == ["fake-model"]
        assert "slots" not in got                # only /props reports slots
    finally:
        await disc.stop()
        det.close()


async def test_discoverer_authenticates_keyed_engines(fake_launcher, tmp_path):
    """Real-fleet behavior (verified 2026-12-22 against the live engines):
    keyed engines answer 401 on /props and /v1/models without the Bearer key
    (/health stays open). Discovery must send the backend's own key - and a
    wrong key must detect nothing silently, never look like a failure."""
    h = fake_launcher(props_enabled=True, slots=2, images=True,
                      n_ctx=8192, api_key="s3cret")
    ok = mk_state("ok", base_url=h.base_url + "/v1", api_key="s3cret")
    bad = mk_state("bad", base_url=h.base_url + "/v1", api_key="wrong")
    bad_state_before = bad.state
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"ok": ok, "bad": bad}, det, interval=60.0)
    disc.start()
    try:
        assert await _wait(lambda: "vision" in det.get("ok")), \
            "keyed engine was never detected - key not sent?"
        got = det.get("ok")
        assert got["models"] == ["fake-model"]
        assert got["slots"] == 2 and got["max_context"] == 8192
        # the wrong-key backend gets polled but detects nothing, silently
        await asyncio.sleep(0.3)                  # at least one more cycle
        assert disc.hits.get("bad", 0) >= 1
        assert det.get("bad") == {}, "401 must not produce facts"
        assert bad.state == bad_state_before, "401 must not change state"
    finally:
        await disc.stop()
        det.close()


async def test_discoverer_skip_rules(fake_launcher, tmp_path):
    """Disabled backends, offline/loading states and backends whose AUTO
    fields are ALL manual are skipped: no requests, no writes."""
    h = fake_launcher(props_enabled=True)
    st_on = mk_state("on", base_url=h.base_url + "/v1")
    st_off = mk_state("off", base_url=h.base_url + "/v1")
    st_off.state = State.OFFLINE
    st_dis = mk_state("dis", base_url=h.base_url + "/v1", enabled=False)
    st_pin = mk_state("pin", base_url=h.base_url + "/v1")
    for f in AUTO_FIELDS:
        st_pin.backend.set_manual(f, getattr(st_pin.backend, f))
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"on": st_on, "off": st_off, "dis": st_dis, "pin": st_pin},
                      det, interval=60.0)
    disc.start()
    try:
        assert await _wait(lambda: disc.hits.get("on", 0) >= 1)
        assert disc.hits.get("off", 0) == 0
        assert disc.hits.get("dis", 0) == 0
        assert disc.hits.get("pin", 0) == 0, "fully-manual backend must be skipped"
        assert "vision" in det.get("on") or "models" in det.get("on")
    finally:
        await disc.stop()
        det.close()


async def test_discoverer_fingerprints_family(fake_launcher, tmp_path):
    """0.7.0: the /props + /v1/models bodies already fetched are also
    fingerprinted - a llama.cpp-shaped engine gets family=llamacpp with
    zero extra HTTP."""
    h = fake_launcher(props_enabled=True)
    st = mk_state("a", base_url=h.base_url + "/v1")
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"a": st}, det, interval=60.0)
    disc.start()
    try:
        assert await _wait(lambda: det.get("a").get("family") == "llamacpp"), \
            "never fingerprinted"
    finally:
        await disc.stop()
        det.close()


async def test_discoverer_generic_engine_gets_no_family(fake_launcher, tmp_path):
    """A generic OpenAI shim (no /props) carries no verified identifying
    signal: models alone must not invent a family badge."""
    h = fake_launcher()                          # props disabled -> 404
    st = mk_state("a", base_url=h.base_url + "/v1")
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"a": st}, det, interval=60.0)
    disc.start()
    try:
        assert await _wait(lambda: "models" in det.get("a")), "never detected"
        assert "family" not in det.get("a")      # nothing to claim
    finally:
        await disc.stop()
        det.close()


# ---------- fleet audit 2027-01-01: family-change watch (item 3) ----------

def test_family_watch_first_detection_never_fires():
    """Going from unknown to known is not a CHANGE: the first fingerprint
    establishes the family without firing (no old family to report)."""
    w = FamilyWatch()
    assert w.observe("a", "strata") is None
    assert w.confirmed("a") == "strata"
    assert w.observe("a", "strata") is None      # stability
    assert w.observe("a", "") is None            # blip clears pending
    assert w.confirmed("a") == "strata"          # ...keeps confirmed


def test_family_watch_fires_on_three_consecutive_new_polls():
    w = FamilyWatch()
    w.observe("a", "strata")                     # confirmed
    assert w.observe("a", "basalt") is None      # streak 1
    assert w.observe("a", "strata") is None      # back to confirmed: clear
    assert w.observe("a", "basalt") is None      # streak 1 again
    assert w.observe("a", "basalt") is None      # streak 2
    assert w.observe("a", "basalt") == "strata"  # streak 3: FIRES, old family
    assert w.confirmed("a") == "basalt"
    # post-fire: the next flip needs its own fresh streak
    assert w.observe("a", "strata") is None
    assert w.observe("a", "strata") is None
    assert w.observe("a", "strata") == "basalt"


def test_family_watch_differing_family_restarts_streak():
    w = FamilyWatch()
    w.observe("a", "strata")
    w.observe("a", "basalt")                     # streak 1
    w.observe("a", "qwen4")                      # different: restart at 1
    assert w.observe("a", "basalt") is None      # streak 1 (not 2)
    assert w.observe("a", "basalt") is None      # streak 2
    assert w.observe("a", "basalt") == "strata"  # streak 3 fires


def test_family_watch_blip_clears_pending():
    """A poll that fingerprints nothing must not accumulate toward a
    flip - the streak restarts from 1 after the gap."""
    w = FamilyWatch()
    w.observe("a", "strata")
    w.observe("a", "basalt")                     # streak 1
    assert w.observe("a", "") is None            # blip clears
    assert w.observe("a", "basalt") is None      # streak 1 again (not 2)
    assert w.observe("a", "basalt") is None      # streak 2
    assert w.observe("a", "basalt") == "strata"  # streak 3 fires


def test_family_watch_forget():
    """Purge sites drop the backend: a re-added id starts fresh (the
    pre-forget streak is gone; first detection establishes without firing)."""
    w = FamilyWatch()
    w.observe("a", "strata")
    w.observe("a", "basalt")                     # mid-streak
    w.forget("a")
    assert w.confirmed("a") == ""
    assert w.observe("a", "basalt") is None      # first detection again
    assert w.confirmed("a") == "basalt"


def _scripted_discoverer(tmp_path, monkeypatch, script, cb):
    """Discoverer driven poll-by-poll with a scripted fingerprint and a
    dead backend URL (both endpoints fail silently - the watch is fed the
    scripted family either way). Returns (disc, st, det)."""
    import httpx
    import wp.discovery as disc_mod
    fams = iter(script)
    monkeypatch.setattr(disc_mod, "fingerprint",
                        lambda props=None, models=None: next(fams, ""))
    st = mk_state("a", base_url="http://127.0.0.1:9/v1")
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"a": st}, det, interval=60.0, on_family_change=cb)
    disc._client = httpx.AsyncClient(timeout=0.5, trust_env=False)
    return disc, st, det


async def test_discoverer_family_flip_fires_callback_once(tmp_path, monkeypatch):
    """Five scripted polls (strata x2, basalt x3): the callback fires
    exactly once - on the third consecutive basalt poll - carrying
    old->new, and the Detected store stays consistent throughout."""
    flips = []
    disc, st, det = _scripted_discoverer(
        tmp_path, monkeypatch,
        ["strata", "strata", "basalt", "basalt", "basalt"],
        lambda bid, old, new: flips.append((bid, old, new)))
    try:
        for _ in range(5):
            await disc._discover(st)
    finally:
        await disc._client.aclose()
        det.close()
    assert flips == [("a", "strata", "basalt")]
    assert disc.family_watch.confirmed("a") == "basalt"
    assert det.get("a").get("family") == "basalt"


async def test_discoverer_family_blip_does_not_accumulate(tmp_path, monkeypatch):
    """A poll that fingerprints nothing (engine down / junk body) clears
    the streak: the flip needs three CONSECUTIVE polls after the gap."""
    flips = []
    disc, st, det = _scripted_discoverer(
        tmp_path, monkeypatch,
        ["strata", "strata", "basalt", "basalt", "",
         "basalt", "basalt", "basalt"],
        lambda bid, old, new: flips.append((bid, old, new)))
    try:
        for _ in range(8):
            await disc._discover(st)
    finally:
        await disc._client.aclose()
        det.close()
    assert flips == [("a", "strata", "basalt")]   # fired at poll 8, not 5


async def test_discoverer_single_poll_flap_never_fires(tmp_path, monkeypatch):
    flips = []
    disc, st, det = _scripted_discoverer(
        tmp_path, monkeypatch, ["strata", "basalt", "strata", "basalt"],
        lambda bid, old, new: flips.append((bid, old, new)))
    try:
        for _ in range(4):
            await disc._discover(st)
    finally:
        await disc._client.aclose()
        det.close()
    assert flips == []
    assert disc.family_watch.confirmed("a") == "strata"


async def test_discoverer_family_callback_exception_swallowed(tmp_path,
                                                              monkeypatch):
    """Discovery must never break: a raising callback is logged and the
    poll (and the store update) survive."""
    def boom(bid, old, new):
        raise RuntimeError("callback down")
    disc, st, det = _scripted_discoverer(
        tmp_path, monkeypatch,
        ["strata", "strata", "basalt", "basalt", "basalt"], boom)
    try:
        for _ in range(5):
            await disc._discover(st)      # must not raise
    finally:
        await disc._client.aclose()
        det.close()
    assert disc.family_watch.confirmed("a") == "basalt"
    assert det.get("a").get("family") == "basalt"


def _service_discoverer(tmp_path, monkeypatch, cb, fam="llamacpp"):
    """Like _scripted_discoverer but with a CONSTANT fingerprint: the watch
    identity must come from st.observed["service"] (real family_from_service;
    the dead URL means props/models resolve to nothing). Returns
    (disc, st, det)."""
    import httpx
    import wp.discovery as disc_mod
    monkeypatch.setattr(disc_mod, "fingerprint",
                        lambda props=None, models=None: fam)
    st = mk_state("a", base_url="http://127.0.0.1:9/v1")
    det = Detected(str(tmp_path / "d.db"))
    disc = Discoverer({"a": st}, det, interval=60.0, on_family_change=cb)
    disc._client = httpx.AsyncClient(timeout=0.5, trust_env=False)
    return disc, st, det


async def test_discoverer_service_flip_fires_under_constant_fingerprint(
        tmp_path, monkeypatch):
    """The audit's headline case: an in-place strata -> basalt swap serves
    the SAME llama.cpp shapes, so the shape fingerprint never changes.
    The watch resolves identity service-first (badge order minus the pin),
    sees the flip and fires once - while the Detected store keeps the
    pure fingerprint."""
    flips = []
    disc, st, det = _service_discoverer(
        tmp_path, monkeypatch,
        lambda bid, old, new: flips.append((bid, old, new)))
    try:
        st.observed["service"] = "strata"
        await disc._discover(st)                    # establishes strata
        st.observed["service"] = "basalt"
        await disc._discover(st)                    # streak 1
        await disc._discover(st)                    # streak 2
        await disc._discover(st)                    # streak 3 -> fires
    finally:
        await disc._client.aclose()
        det.close()
    assert flips == [("a", "strata", "basalt")]
    assert disc.family_watch.confirmed("a") == "basalt"
    assert det.get("a").get("family") == "llamacpp"   # store = fingerprint


async def test_discoverer_unknown_service_falls_back_to_fingerprint(
        tmp_path, monkeypatch):
    """An unrecognised service string is not guessed (the matcher is
    exact): the watch identity falls back to the shape fingerprint."""
    flips = []
    disc, st, det = _service_discoverer(
        tmp_path, monkeypatch,
        lambda bid, old, new: flips.append((bid, old, new)))
    try:
        st.observed["service"] = "strata"
        await disc._discover(st)                    # establishes strata
        st.observed["service"] = "not-a-family"     # unknown -> fingerprint
        await disc._discover(st)                    # sees llamacpp: streak 1
        await disc._discover(st)                    # streak 2
        await disc._discover(st)                    # streak 3 -> fires
    finally:
        await disc._client.aclose()
        det.close()
    assert flips == [("a", "strata", "llamacpp")]


async def test_watch_identity_ignores_the_manual_pin(tmp_path, monkeypatch):
    """The manual `engine` pin is display-only: it never feeds the watch
    (editing a pin must not wipe learned stats) and never masks a
    service flip."""
    flips = []
    disc, st, det = _service_discoverer(
        tmp_path, monkeypatch,
        lambda bid, old, new: flips.append((bid, old, new)))
    st.backend.engine = "operator-pin"
    try:
        st.observed["service"] = "strata"
        await disc._discover(st)                    # establishes strata
        st.observed["service"] = "basalt"
        await disc._discover(st)                    # streak 1
        await disc._discover(st)                    # streak 2
        await disc._discover(st)                    # streak 3 -> fires
    finally:
        await disc._client.aclose()
        det.close()
    assert flips == [("a", "strata", "basalt")]
    assert disc.family_watch.confirmed("a") == "basalt"


async def test_discoverer_service_blip_clears_streak(tmp_path, monkeypatch):
    """A poll where nothing resolves (no service, no shapes - dead URL)
    feeds "" and clears the streak, exactly like the fingerprint blip
    path: the flip needs three CONSECUTIVE polls after the gap."""
    flips = []
    disc, st, det = _service_discoverer(
        tmp_path, monkeypatch,
        lambda bid, old, new: flips.append((bid, old, new)), fam="")
    try:
        st.observed["service"] = "strata"
        await disc._discover(st)                    # establishes strata
        st.observed["service"] = "basalt"
        await disc._discover(st)                    # streak 1
        await disc._discover(st)                    # streak 2
        st.observed.pop("service")                  # blip: nothing resolves
        await disc._discover(st)                    # clears pending
        st.observed["service"] = "basalt"           # service returns
        await disc._discover(st)                    # streak 1 again
        await disc._discover(st)                    # streak 2
        await disc._discover(st)                    # streak 3 -> fires
    finally:
        await disc._client.aclose()
        det.close()
    assert flips == [("a", "strata", "basalt")]   # fired at poll 7, not 5


def test_on_family_change_resets_stats_and_logs_event(tmp_path):
    """Knob ON: exactly one event carrying old->new (frm/to slots) plus
    the PRE-RESET learned values; learned stats gone afterwards; the
    config object is only ever read, never written."""
    from types import SimpleNamespace

    from wp.events import EventLog
    from wp.server import App
    from wp.stats import Learner

    l = Learner(str(tmp_path / "s.db"))
    l.record_request("a", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)
    pre = l.snapshot()["a"]
    ns = SimpleNamespace(
        config=SimpleNamespace(
            settings=SimpleNamespace(auto_reset_on_engine_change=True)),
        learner=l, events=EventLog())
    App._on_family_change(ns, "a", "strata", "basalt")

    evs = ns.events.recent(10)
    assert len(evs) == 1
    ev = evs[0]
    assert ev["kind"] == "stats"
    assert ev["from"] == "strata" and ev["to"] == "basalt"
    assert "strata" in ev["text"] and "basalt" in ev["text"]
    assert str(pre["prefill_tps"]) in ev["text"]   # pre-reset value kept
    assert l.snapshot().get("a", {}).get("n_samples", 0) == 0
    l.close()


def test_on_family_change_knob_off_keeps_stats_but_still_logs(tmp_path):
    """'Don't touch my stats' is not 'don't tell me': the event fires in
    both knob states; only the reset is gated."""
    from types import SimpleNamespace

    from wp.events import EventLog
    from wp.server import App
    from wp.stats import Learner

    l = Learner(str(tmp_path / "s.db"))
    l.record_request("a", prompt_tokens=2000, output_tokens=32,
                     prefill_s=1.0, decode_s=0.32)
    ns = SimpleNamespace(
        config=SimpleNamespace(
            settings=SimpleNamespace(auto_reset_on_engine_change=False)),
        learner=l, events=EventLog())
    App._on_family_change(ns, "a", "strata", "basalt")

    evs = ns.events.recent(10)
    assert len(evs) == 1
    assert "kept" in evs[0]["text"]
    assert l.snapshot()["a"]["n_samples"] == 1      # stats untouched
    l.close()


def test_on_family_change_no_stats_yet(tmp_path):
    from types import SimpleNamespace

    from wp.events import EventLog
    from wp.server import App
    from wp.stats import Learner

    l = Learner(str(tmp_path / "s.db"))
    ns = SimpleNamespace(
        config=SimpleNamespace(
            settings=SimpleNamespace(auto_reset_on_engine_change=True)),
        learner=l, events=EventLog())
    App._on_family_change(ns, "a", "strata", "basalt")
    assert "nothing learned" in ns.events.recent(1)[0]["text"]
    l.close()
