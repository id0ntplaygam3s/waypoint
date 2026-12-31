"""Seed benchmark (wp/bench.py): measurement accuracy, disable/restore
semantics, failure paths and the admin routes that drive it.

Runs against the fake engine over real HTTP, so SSE parsing, chunk timing
and connection failures behave exactly like a real machine.
"""
import asyncio

import httpx

from wp.backends import BackendState
from wp.bench import SeedBench
from wp.config import Backend, Config, Settings
from wp.events import EventLog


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

async def test_bench_measures_decode_and_prefill(fake_launcher):
    h = fake_launcher(decode_tps=100.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    saved = []
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: saved.append(True))
    assert bench.start(b.id)
    await _wait(bench)
    s = bench.status(b.id)
    assert s["state"] == "done", s
    # simulated engine: 100 tok/s decode over a ~0.6 s window, 2000 tok/s
    # prefill slope; tolerances cover chunk-timing jitter on a loaded CI box
    assert 70 <= s["decode_tps"] <= 140, s
    assert 1400 <= s["prefill_tps"] <= 3000, s
    # seeds written through the save callback, measured values in place
    # (seeds are manual-only fields, so is_manual() is vacuous for them:
    # the values themselves are the assertion)
    assert saved == [True]
    assert b.seed_decode_tps > 0
    assert b.seed_prefill_tps > 0
    # cold-load seed untouched: the API surface cannot measure it
    assert b.seed_cold_load_s == 0.0


async def test_bench_disabled_during_run_restored_after(fake_launcher):
    h = fake_launcher(decode_tps=100.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h, enabled=False)   # prior state: disabled
    enabled_seen = []
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: None)

    async def sampler():
        while bench.running:
            enabled_seen.append(b.enabled)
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


async def test_second_start_refused_while_running(fake_launcher):
    h = fake_launcher(decode_tps=100.0, prefill_tps=2000.0)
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
    assert not saved                      # nothing written on failure
    assert b.enabled is True              # restored
    assert any("failed" in e["text"] for e in events.recent())


async def test_bench_partial_result_when_prefill_probe_fails(fake_launcher):
    # A 500 during the prefill probe must not throw away the decode
    # measurement that already succeeded: report the partial result.
    h = fake_launcher(decode_tps=100.0, prefill_tps=2000.0)
    b, st, cfg = _mk(h)
    saved = []
    bench = SeedBench(cfg, {b.id: st}, EventLog(), save=lambda: saved.append(True))
    assert bench.start(b.id)
    # wait for the decode window (~0.6 s at 100 tok/s), then arm a 500 on
    # the engine: the in-flight decode stream is unaffected (the lever is
    # checked at request start), the prefill probe requests eat it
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
        assert seen_decoding, "decode window never observed"
        await h.lever(c, fail_next=2)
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


# ---------- routes (admin API) ----------

def _client(base):
    import httpx
    return httpx.AsyncClient(base_url=base, trust_env=False, timeout=30)


async def test_bench_routes_start_poll_done_and_persist(
        fake_launcher, waypoint_launcher, tmp_path):
    import json
    h = fake_launcher(decode_tps=100.0, prefill_tps=2000.0)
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
