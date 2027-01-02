"""Seed benchmark (wp/bench.py): measurement accuracy, disable/restore
semantics, failure paths and the admin routes that drive it.

Runs against the fake engine over real HTTP, so SSE parsing, chunk timing
and connection failures behave exactly like a real machine.
"""
import asyncio
import json

import httpx
import pytest

from wp.backends import BackendState
from wp.bench import (PREFILL_LARGE_MAX_TOKENS, PREFILL_LARGE_MIN_TOKENS,
                      SeedBench, _tagged, prefill_large_tokens)
from wp.config import Backend, Config, Settings
from wp.events import EventLog
from wp.stats import Learner


def _mk(fake_handle, bid="b1", base_url=None, **bkw):
    b = Backend(id=bid, name=bid,
                base_url=base_url or fake_handle.base_url + "/v1",
                models=["fake-model"], **bkw)
    st = BackendState(backend=b)
    cfg = Config(settings=Settings(default_model="fake-model"), backends=[b])
    return b, st, cfg


async def _wait(bench, timeout=60):
    await asyncio.wait_for(bench._task, timeout)


# ---------- unit: measurement ----------

def _backend_with_context(mc):
    return Backend(id="b1", name="b1", base_url="http://192.0.2.1/v1",
                   models=["fake-model"], max_context=mc)


def test_prefill_large_scales_with_context():
    # quarter of the window, clamped: unknown/small windows fall back to
    # the floor, deep ones cap out so the probe stays bounded
    assert prefill_large_tokens(_backend_with_context(0)) == PREFILL_LARGE_MIN_TOKENS
    assert prefill_large_tokens(_backend_with_context(8192)) == PREFILL_LARGE_MIN_TOKENS
    assert prefill_large_tokens(_backend_with_context(65536)) == 16384
    assert prefill_large_tokens(_backend_with_context(131072)) == PREFILL_LARGE_MAX_TOKENS
    assert prefill_large_tokens(_backend_with_context(10 ** 9)) == PREFILL_LARGE_MAX_TOKENS


def test_prefill_tags_are_unique_per_sample():
    # identical prompts would be answered from the engine's prefix cache;
    # every sample carries a fresh tag so each probe is cold
    a, b = _tagged("same body"), _tagged("same body")
    assert a != b
    assert a.endswith("same body") and b.endswith("same body")


async def test_bench_deep_context_probe(fake_launcher):
    # a 64k-window backend gets the 16k large anchor end to end; the fake
    # prefill is fast so the run stays cheap, and the slope must still
    # land on the simulated rate
    h = fake_launcher(decode_tps=500.0, prefill_tps=20000.0)
    b, st, cfg = _mk(h)
    b.max_context = 65536
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    assert bench.start(b.id)
    await _wait(bench, timeout=90)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert 10000 <= s["prefill_tps"] <= 40000, s


async def test_bench_measures_decode_and_prefill(fake_launcher):
    h = fake_launcher(decode_tps=100.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    saved = []
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: saved.append(True))
    assert bench.start(b.id)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    # simulated engine: 100 tok/s decode over ~2.6 s windows (median of
    # 3 reps), 2000 tok/s prefill slope; tolerances cover chunk-timing
    # jitter on a loaded CI box
    assert 70 <= s["decode_tps"] <= 140, s
    assert 1400 <= s["prefill_tps"] <= 3000, s
    # an engine that never reasons on the prompt measures plain content
    # speed: the regime is reported as "none", not hidden
    assert s["regime"] == "none", s
    # seeds written through the save callback, measured values in place
    # (seeds are manual-only fields, so is_manual() is vacuous for them:
    # the values themselves are the assertion)
    assert saved == [True]
    assert b.seed_decode_tps > 0
    assert b.seed_prefill_tps > 0
    # cold-load seed untouched on a plain run: cold measurement is
    # opt-in (0.8.17) and the API surface alone cannot force it
    assert b.seed_cold_load_s == 0.0


async def test_bench_seed_write_reseeds_divergence_latch(fake_launcher,
                                                         tmp_path):
    """0.8.17: writing seeds is an observation-free path - the run hands
    the fresh values to the learner (Learner.reseed), so a divergence
    latch fired against the OLD seed does not survive the bench run."""
    h = fake_launcher(decode_tps=100.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    l = Learner(str(tmp_path / "db.sqlite"))
    # latch: learned ~4008 tok/s against seed 10
    l.record_request("b1", prompt_tokens=1000, output_tokens=100,
                     prefill_s=0.05, decode_s=0.32, seed_prefill_tps=10.0)
    assert l.snapshot()["b1"]["seed_divergence"]
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None,
                      learner=l)
    assert bench.start(b.id)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    # the measured prefill seed (same band as the test above) lands
    # within 3x of the learned 4008: the latch re-arms with no observation
    assert 1400 <= b.seed_prefill_tps <= 3000
    assert l.snapshot()["b1"]["seed_divergence"] == []
    l.close()


# ---------- cold-load phase (opt-in, 0.8.17) ----------


async def test_bench_cold_phase_measured_and_written(fake_launcher):
    """Basalt family (needs_model), keyed engine: the run POSTs the
    family's sleep route NAMING the model (an empty control body is a
    GLOBAL hold on a real engine) carrying the backend's key, times the
    wake through ONE minimal completion, writes seed_cold_load_s and
    POSTs the wake route to restore. The fake's cold_load_s lever makes
    the wake measurable: the probe pays exactly that much before the
    first generation chunk."""
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0,
                      api_key="ctl-key-1")
    b, st, cfg = _mk(h, engine="basalt", api_key="ctl-key-1")
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    async with httpx.AsyncClient(timeout=10) as c:
        await h.lever(c, cold_load_s=0.3)
    assert bench.start(b.id, cold=True)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    # asyncio.sleep never returns early: the probe pays >= the lever
    assert s["cold_s"] is not None and s["cold_s"] >= 0.25, s
    assert s["cold_reason"] == "", s
    assert b.seed_cold_load_s >= 0.2, s
    # the wire facts: control paths at the host root, model named,
    # sleep before wake - and the plain phases still landed
    assert [(p, body) for p, body in h.engine.control_calls] == [
        ("/sleep", {"model": "fake-model"}),
        ("/wake", {"model": "fake-model"})]
    assert b.seed_decode_tps > 0 and b.seed_prefill_tps > 0


async def test_bench_cold_strata_control_bodies_are_empty(fake_launcher):
    """Strata family (needs_model=False): the control bodies are EMPTY -
    /unload and /load take no model (verified wire shape 2027-01-01).
    The phase measures the same way."""
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h, engine="strata")
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    async with httpx.AsyncClient(timeout=10) as c:
        await h.lever(c, cold_load_s=0.3)
    assert bench.start(b.id, cold=True)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert s["cold_s"] is not None and s["cold_reason"] == "", s
    assert [(p, body) for p, body in h.engine.control_calls] == [
        ("/unload", {}), ("/load", {})]


async def test_bench_cold_skipped_without_capability(fake_launcher):
    """Generic family (no pin, no fingerprint): the OpenAI surface cannot
    force an unload - the run completes, reports the skip reason, leaves
    the cold seed untouched, and never touches a control route."""
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    assert bench.start(b.id, cold=True)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert s["cold_s"] is None and s["cold_reason"], s
    assert "no verified cold control" in s["cold_reason"], s
    assert "cold load skipped" in s["detail"], s
    assert b.seed_cold_load_s == 0.0
    assert h.engine.control_calls == []
    assert b.seed_decode_tps > 0          # the plain phases still land


async def test_bench_cold_skipped_when_engine_busy(fake_launcher):
    """409 from the sleep route (the engine is busy and refused the cold
    force): the phase reports the skip and keeps the seeds the plain
    phases already measured - a refused cold force throws nothing away."""
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h, engine="basalt")
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    async with httpx.AsyncClient(timeout=10) as c:
        await h.lever(c, sleep_status=409)
    assert bench.start(b.id, cold=True)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert s["cold_s"] is None and "busy" in s["cold_reason"], s
    assert b.seed_cold_load_s == 0.0
    assert b.seed_decode_tps > 0
    # the refused call was still recorded: the route was reached
    assert h.engine.control_calls
    assert h.engine.control_calls[0][0] == "/sleep"


async def test_bench_cold_control_key_refused_skips(fake_launcher):
    """Both profiled families gate every POST through the same key check
    (source-read 2027-01-01): a wrong backend key makes the engine refuse
    the control POST - the phase skips with a reason, the seed stays."""
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0,
                      api_key="ctl-key-1")
    b, st, cfg = _mk(h, engine="basalt", api_key="wrong-key")
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    assert bench.start(b.id, cold=True)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert s["cold_s"] is None
    assert "rejected the control key" in s["cold_reason"], s
    assert b.seed_cold_load_s == 0.0
    assert b.seed_decode_tps > 0          # the plain phases still land


async def test_bench_cold_restore_failure_still_writes(fake_launcher):
    """Wake is courtesy, not requirement: a failing /wake warns and keeps
    the measured number - both profiled families self-load on the next
    request without the restore."""
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h, engine="basalt")
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    async with httpx.AsyncClient(timeout=10) as c:
        await h.lever(c, cold_load_s=0.3, wake_status=500)
    assert bench.start(b.id, cold=True)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert s["cold_s"] is not None and s["cold_reason"] == "", s
    assert b.seed_cold_load_s >= 0.2
    # the wake was attempted anyway, and its failure changed nothing
    assert [p for p, _ in h.engine.control_calls] == ["/sleep", "/wake"]


async def test_bench_measures_thinking_regime(fake_launcher):
    # A thinking engine whose token budget is eaten by reasoning: every
    # decode rep is a pure-reasoning window, so the measurement lands on
    # the reasoning rate (~100 tok/s), not the content rate the same
    # engine answers at (500 tok/s) - the worst case real traffic hits -
    # and the run reports the regime it measured.
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    events = EventLog()
    bench = SeedBench(cfg, {b.id: st}, events, save=lambda: None)
    async with httpx.AsyncClient(timeout=10) as c:
        await h.lever(c, reasoning_tokens=120, reasoning_tps=100.0,
                      exhausted_by_reasoning=True)
    assert bench.start(b.id)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert 60 <= s["decode_tps"] <= 160, s
    assert s["regime"] == "thinking", s
    assert any("thinking" in e["text"] for e in events.recent())


async def test_bench_disabled_during_run_restored_after(fake_launcher,
                                                        tmp_path):
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h, enabled=False)   # prior state: disabled
    marker = tmp_path / "bench-intent.json"
    enabled_seen = []
    marker_seen = []
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None,
                      marker_path=str(marker))

    async def sampler():
        while bench.running:
            enabled_seen.append(b.enabled)
            if marker.exists() and not marker_seen:
                marker_seen.append(json.loads(marker.read_text()))
            await asyncio.sleep(0.02)

    assert bench.start(b.id)
    task = asyncio.create_task(sampler())
    await _wait(bench)
    await task
    assert enabled_seen, "benchmark finished too fast to sample"
    assert not any(enabled_seen), "backend must stay disabled while measuring"
    # prior state (disabled) restored, not force-enabled
    assert b.enabled is False
    # the saved config must not carry the temporary disable either:
    # restore happens BEFORE the write; the measurement still landed
    assert b.seed_decode_tps > 0
    # the durable record carried the pre-bench state during the run and
    # is cleaned up after it: a kill mid-run recovers from it, and a
    # backend disabled before the benchmark never comes back enabled
    assert marker_seen, "intent marker never observed during the run"
    assert marker_seen[0]["backends"] == {b.id: False}
    assert not marker.exists()


# ---------- interruption safety ----------


async def test_cancelled_run_persists_restore_and_clears_marker(
        fake_launcher, tmp_path):
    # docker-stop shape: the run is cancelled mid-measurement. The
    # graceful ending still restores the pre-bench state, persists it
    # and clears the marker - only a kill that skips the finally needs
    # the marker at the next startup.
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    saved = []
    marker = tmp_path / "bench-intent.json"
    bench = SeedBench(cfg, {b.id: st}, EventLog(),
                      save=lambda: saved.append(True),
                      marker_path=str(marker))
    assert bench.start(b.id)
    await asyncio.sleep(0.5)          # past the settle, into measurement
    await bench.shutdown()            # cancel + await, like app shutdown
    assert b.enabled is True
    assert saved, "the restore must be persisted on the cancel path"
    assert not marker.exists()


def _disk_config(tmpdir, **bkw):
    """A config file as a killed process would leave it, plus its fresh
    load - what the next startup sees."""
    cfg = Config(
        settings=Settings(default_model="fake-model", probe_interval_s=3600),
        backends=[Backend(id="b1", name="b1", base_url="http://127.0.0.1:1/v1",
                          models=["fake-model"], **bkw)])
    cfg.save(str(tmpdir / "config.json"))
    fresh = Config.from_dict(json.loads((tmpdir / "config.json").read_text()))
    return fresh


async def test_hard_kill_recovery_restores_prior_enabled(waypoint_launcher,
                                                         tmp_path):
    # Kill shape: the run disabled the backend, a concurrent admin save
    # put the temporary disable on disk, then the process died (SIGKILL /
    # crash / power loss - no finally ran). The marker records the
    # pre-bench state; startup recovery must put it back and persist it.
    disk = _disk_config(tmp_path, enabled=False)   # disable reached the file
    marker = tmp_path / "bench-intent.json"
    marker.write_text(json.dumps({"backends": {"b1": True},
                                  "started_at": 0.0}))
    _base, appobj = waypoint_launcher(disk, str(tmp_path / "db.sqlite"),
                                      str(tmp_path / "config.json"))
    b = appobj.config.backend("b1")
    assert b is not None and b.enabled is True    # pre-bench state restored
    assert not marker.exists()                    # marker consumed
    rec = next(x for x in json.loads((tmp_path / "config.json").read_text())
               ["backends"] if x["id"] == "b1")
    assert rec.get("enabled", True) is True       # restore persisted
    assert any("recovered" in e["text"] for e in appobj.events.recent())


async def test_hard_kill_recovery_keeps_prior_disabled(waypoint_launcher,
                                                       tmp_path):
    # The contract in its sharpest form: a backend disabled BEFORE the
    # benchmark stays disabled after a kill mid-run - recovery restores
    # the recorded pre-bench state in both directions, never force-
    # enables.
    disk = _disk_config(tmp_path, enabled=False)
    marker = tmp_path / "bench-intent.json"
    marker.write_text(json.dumps({"backends": {"b1": False},
                                  "started_at": 0.0}))
    _base, appobj = waypoint_launcher(disk, str(tmp_path / "db.sqlite"),
                                      str(tmp_path / "config.json"))
    b = appobj.config.backend("b1")
    assert b is not None and b.enabled is False   # stays disabled
    assert not marker.exists()
    rec = next(x for x in json.loads((tmp_path / "config.json").read_text())
               ["backends"] if x["id"] == "b1")
    assert rec.get("enabled", True) is False      # disable survived on disk
    assert not any("recovered" in e["text"] for e in appobj.events.recent())


async def test_hard_kill_recovery_tolerates_missing_and_corrupt_markers(
        waypoint_launcher, tmp_path):
    # A marker naming a backend that no longer exists: nothing to
    # restore, marker consumed, startup unaffected.
    d = tmp_path / "missing"
    d.mkdir()
    disk = _disk_config(d)
    marker = d / "bench-intent.json"
    marker.write_text(json.dumps({"backends": {"gone": True},
                                  "started_at": 0.0}))
    _base, appobj = waypoint_launcher(disk, str(d / "db.sqlite"),
                                      str(d / "config.json"))
    assert appobj.config.backend("b1").enabled is True
    assert not marker.exists()

    # A corrupt marker: discarded, startup unaffected.
    d2 = tmp_path / "corrupt"
    d2.mkdir()
    disk2 = _disk_config(d2)
    marker2 = d2 / "bench-intent.json"
    marker2.write_text("this is not json {{{")
    _base2, appobj2 = waypoint_launcher(disk2, str(d2 / "db.sqlite"),
                                        str(d2 / "config.json"))
    assert appobj2.config.backend("b1").enabled is True
    assert not marker2.exists()


async def test_second_start_refused_while_running(fake_launcher):
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    assert bench.start(b.id)
    assert not bench.start(b.id)          # one run at a time, gateway-wide
    assert bench.status("other-bid")["state"] == "idle"   # per-bid isolation
    await _wait(bench)
    assert bench.status(b.id)["state"] == "done"


async def test_unreachable_engine_errors_and_restores(fake_launcher):
    h = fake_launcher()                   # real engine, but we point elsewhere
    b, st, cfg = _mk(h, base_url="http://127.0.0.1:1/v1")
    saved = []
    events = EventLog()
    bench = SeedBench(cfg, {b.id: st}, events, save=lambda: saved.append(True))
    assert bench.start(b.id)
    await _wait(bench, timeout=30)
    s = bench.status(b.id)
    assert s["state"] == "error" and s["detail"]
    # the error path still persists the restored config (a concurrent
    # admin save during the run may have put the temporary disable on
    # disk) - but no seeds were written
    assert saved == [True]
    assert b.seed_decode_tps == 0.0
    assert b.enabled is True              # restored
    assert any("failed" in e["text"] for e in events.recent())


async def test_bench_partial_result_when_prefill_probe_fails(fake_launcher):
    # 500s on every prefill request must not throw away the decode
    # measurement that already succeeded: report the partial result.
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    saved = []
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: saved.append(True))
    assert bench.start(b.id)
    # wait for the decode phase to finish (warm-up + 3 reps at ~2.6 s each),
    # then arm 500s: the lever is checked at request start, so at most the
    # first prefill request slips through - either way a prompt size ends up
    # with no usable sample and the prefill probe raises
    seen_prefill = False
    deadline = asyncio.get_running_loop().time() + 45
    async with httpx.AsyncClient(timeout=10) as c:
        while asyncio.get_running_loop().time() < deadline:
            state = bench.status(b.id)["state"]
            if state == "measuring_prefill":
                seen_prefill = True
                break
            if state in ("done", "error"):
                break
            await asyncio.sleep(0.01)
        assert seen_prefill, "prefill phase never observed"
        await h.lever(c, fail_next=8)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert s["decode_tps"] and s["decode_tps"] > 0, s
    assert s["prefill_tps"] is None, s
    assert "prefill probe failed" in s["detail"], s
    # the decode seed was still written; the prefill seed left at default
    assert saved == [True]
    assert b.seed_decode_tps > 0
    assert b.seed_prefill_tps == 0.0
    assert b.enabled is True              # restored


async def test_bench_failed_decode_rep_is_skipped(fake_launcher):
    # One 500 landing mid-decode must not kill the run: the failed rep is
    # skipped and the median of the survivors is reported.
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)
    assert bench.start(b.id)
    seen_decoding = False
    deadline = asyncio.get_running_loop().time() + 30
    async with httpx.AsyncClient(timeout=10) as c:
        while asyncio.get_running_loop().time() < deadline:
            state = bench.status(b.id)["state"]
            if state == "decoding":
                seen_decoding = True
                break
            if state in ("done", "error"):
                break
            await asyncio.sleep(0.01)
        assert seen_decoding, "decode phase never observed"
        # the in-flight request already passed the lever check; exactly one
        # later request eats the 500 and is skipped
        await h.lever(c, fail_next=1)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    assert s["decode_tps"] and s["decode_tps"] > 0, s
    assert s["prefill_tps"] and s["prefill_tps"] > 0, s


# ---------- routes (admin API) ----------

def _client(base):
    import httpx
    return httpx.AsyncClient(base_url=base, trust_env=False, timeout=30)


async def test_bench_routes_start_poll_done_and_persist(
        fake_launcher, waypoint_launcher, tmp_path):
    import json
    h = fake_launcher(decode_tps=500.0, prefill_tps=2000.0)
    cfg = Config(
        settings=Settings(default_model="fake-model", probe_interval_s=0.3),
        backends=[Backend(id="b1", name="b1", base_url=h.base_url + "/v1",
                          models=["fake-model"])])
    cfg_path = str(tmp_path / "config.json")
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"), cfg_path)
    async with _client(base) as c:
        # unknown backend -> 404
        r = await c.post("/admin/api/backends/nope/benchmark")
        assert r.status_code == 404
        # start
        r = await c.post("/admin/api/backends/b1/benchmark")
        assert r.status_code == 200 and r.json()["ok"] is True
        # second start refused while running
        r = await c.post("/admin/api/backends/b1/benchmark")
        assert r.status_code == 409
        # poll until done (or error)
        deadline = asyncio.get_running_loop().time() + 60
        s = {}
        while asyncio.get_running_loop().time() < deadline:
            r = await c.get("/admin/api/backends/b1/benchmark")
            assert r.status_code == 200
            s = r.json()
            if s["state"] in ("done", "error"):
                break
            await asyncio.sleep(0.2)
        assert s["state"] == "done", s
        assert s["decode_tps"] and s["prefill_tps"]
        # seeds persisted to the config file, enabled flag NOT persisted as
        # false (the save form omits fields at their default: enabled was
        # restored before the write, so the file never sees the disable)
        on_disk = json.loads(open(cfg_path).read())
        rec = next(x for x in on_disk["backends"] if x["id"] == "b1")
        assert rec.get("enabled", True) is True
        assert rec["seed_decode_tps"] > 0 and rec["seed_prefill_tps"] > 0


async def test_bench_route_gated_like_the_rest(fake_launcher,
                                               waypoint_launcher, tmp_path):
    # login_required mode: anonymous benchmark calls are refused
    from wp.server import hash_password
    h = fake_launcher()
    cfg = Config(
        settings=Settings(default_model="fake-model", login_required=True,
                          admin_password_hash=hash_password("pw12345678")),
        backends=[Backend(id="b1", name="b1", base_url=h.base_url + "/v1",
                          models=["fake-model"])])
    base, _app = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                   str(tmp_path / "config.json"))
    async with _client(base) as c:
        r = await c.post("/admin/api/backends/b1/benchmark")
        assert r.status_code in (401, 403)
        r = await c.get("/admin/api/backends/b1/benchmark")
        assert r.status_code in (401, 403)
