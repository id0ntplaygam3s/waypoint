"""Measure what Waypoint adds to each request - numbers, not claims.

Run from the waypoint/ folder:

    python scripts/bench_overhead.py

Part 1 (micro): pure-CPU cost of the per-request prediction path -
  token estimate, session key, ETA scoring over the 3-box fleet, dispatch
  through the router queue, and learning + SQLite persistence.

Part 2 (e2e delta): the same fake engine served the same request two ways -
  direct vs through Waypoint. The fake engine is configured to do almost no
  work, so the delta is dominated by Waypoint's fixed per-request work plus
  one extra localhost HTTP hop. Rounds are interleaved so drift cancels.
"""
from __future__ import annotations

import asyncio
import os
import socket
import statistics
import sys
import tempfile
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, os.path.join(_ROOT, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import httpx
import uvicorn

from fake_backend import build_app, make_engine
from wp.backends import BackendState, InFlightHandle, State
from wp.config import Backend, Config, Settings
from wp.proxy import estimate_tokens, needs_vision, session_key
from wp.router import Job, Router
from wp.stats import Learner


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def serve(app) -> tuple:
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    assert server.started, "server failed to start"
    return server, thread, f"http://127.0.0.1:{port}"


def med(xs) -> float:
    return statistics.median(xs)


def p95(xs) -> float:
    xs = sorted(xs)
    return xs[int(0.95 * (len(xs) - 1))]


def mk_state(bid: str, tps: float, cold: float = 0.0) -> BackendState:
    st = BackendState(backend=Backend(
        id=bid, name=bid, base_url=f"http://{bid}.test/v1",
        models=["m"], slots=1, seed_decode_tps=tps,
        seed_prefill_tps=2000.0, seed_cold_load_s=cold))
    st.state = State.ONLINE_IDLE
    return st


# ---------------------------------------------------------------- part 1

def bench_micro() -> None:
    print("=== Part 1: per-request CPU cost (prediction math, no network) ===")

    # --- realistic ~8 KB conversation -----------------------------------
    msgs = [{"role": "system", "content": "You are a helpful coding assistant. " * 50}]
    for i in range(12):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role,
                     "content": f"def f{i}():\n    return {i}  # explain this\n" + "x" * 500})
    body = {"model": "m", "messages": msgs, "max_tokens": 300}
    chars = sum(len(m["content"]) for m in msgs)

    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        estimate_tokens(body)
        needs_vision(body)
    t_tokens = (time.perf_counter() - t0) / n * 1e6

    t0 = time.perf_counter()
    for _ in range(n):
        session_key(body, {})
    t_key = (time.perf_counter() - t0) / n * 1e6

    print(f"  conversation size           : {chars / 1024:.1f} KB, {len(msgs)} messages")
    print(f"  estimate_tokens+needs_vision: {t_tokens:8.1f} us")
    print(f"  session_key (sha256<=4KB)   : {t_key:8.1f} us")

    # --- 3-box fleet with learned stats ----------------------------------
    tmp = tempfile.mkdtemp()
    learner = Learner(os.path.join(tmp, "stats.db"))
    for bid, tps in (("pc", 280.0), ("s1", 85.0), ("s2", 35.0)):
        for _ in range(10):
            learner.record_request(bid, prompt_tokens=500, output_tokens=300,
                                   prefill_s=0.25, decode_s=300.0 / tps)
    states = {"pc": mk_state("pc", 280.0), "s1": mk_state("s1", 85.0),
              "s2": mk_state("s2", 35.0, cold=80.0)}
    cfg = Config(settings=Settings(), backends=[st.backend for st in states.values()])
    router = Router(cfg, states, learner)
    job = Job(rid="r1", input_tokens=500, output_pred=300.0, model="m")

    n = 5000
    t0 = time.perf_counter()
    for _ in range(n):
        best = router.best_backend(job)
    t_score = (time.perf_counter() - t0) / n * 1e6
    print(f"  ETA score, 3 boxes all idle : {t_score:8.1f} us   (winner: {best.backend_id})")

    # scenario: pc busy with a 20 s job (5 s already run), s2 cold
    now = time.time()
    states["pc"].active.append(InFlightHandle(
        rid="busy", dispatched_at=now - 5.0, eta_total_s=20.0,
        first_token_expected_at=now + 1.0))
    t0 = time.perf_counter()
    for _ in range(n):
        best = router.best_backend(job)
    t_score_busy = (time.perf_counter() - t0) / n * 1e6
    print(f"  ETA score, pc busy + s2 cold: {t_score_busy:8.1f} us   (winner: {best.backend_id})")
    states["pc"].active.clear()

    # --- full async dispatch path (locks, queue pump, decision record) ----
    async def bench_submit() -> float:
        ts = []
        for i in range(300):
            j = Job(rid=f"s{i}", input_tokens=500, output_pred=300.0, model="m")
            t0 = time.perf_counter()
            await router.submit(j)
            ts.append((time.perf_counter() - t0) * 1e6)
            await router.finish(j)
        return med(ts)

    t_submit = asyncio.run(bench_submit())
    print(f"  router.submit -> dispatched : {t_submit:8.1f} us   (median)")

    # --- learning + SQLite persistence (the only disk I/O per request) ----
    n = 300

    def one_record() -> float:
        t0 = time.perf_counter()
        learner.record_request("pc", prompt_tokens=500, output_tokens=300,
                               prefill_s=0.25, decode_s=1.0, cold_load_s=None)
        return (time.perf_counter() - t0) * 1e6

    ts = [one_record() for _ in range(20)]        # warmup
    ts += [one_record() for _ in range(n)]
    print(f"  learn + SQLite commit       : median {med(ts):8.1f} us   p95 {p95(ts):8.1f} us")

    # breakdown: EWMA math alone (persist stubbed out)
    real_persist = learner._persist
    learner._persist = lambda bid: None
    ts = [one_record() for _ in range(n)]
    print(f"    ... of which EWMA math    : median {med(ts):8.1f} us")

    # write-behind simulation: EWMA every request, disk commit every 50th
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        learner.record_request("pc", prompt_tokens=500, output_tokens=300,
                               prefill_s=0.25, decode_s=1.0, cold_load_s=None)
        if i % 50 == 49:
            real_persist("pc")
        ts.append((time.perf_counter() - t0) * 1e6)
    print(f"    ... amortized, commit/50  : median {med(ts):8.1f} us")
    learner._persist = real_persist
    real_persist("pc")
    learner.close()


# ---------------------------------------------------------------- part 2

async def bench_e2e() -> None:
    print()
    print("=== Part 2: end-to-end delta (real HTTP, same fake engine) ===")
    servers = []
    try:
        # engine does almost no work so the delta is Waypoint's fixed cost
        engine, cfg = make_engine(decode_tps=50000.0, prefill_tps=200000.0)
        servers.append(serve(build_app(cfg, engine)))
        direct_base = servers[-1][2]

        from wp.server import App
        tmp = tempfile.mkdtemp()
        wp_cfg = Config(
            settings=Settings(api_keys=["bench"], default_model="fake-model"),
            backends=[Backend(id="fake", name="fake", base_url=direct_base + "/v1",
                              models=["fake-model"], slots=1,
                              seed_decode_tps=50000.0, seed_prefill_tps=200000.0)])
        appobj = App(wp_cfg, os.path.join(tmp, "wp.db"))
        servers.append(serve(appobj.app))
        wp_base = servers[-1][2]

        body = {"model": "fake-model",
                "messages": [{"role": "user", "content": "say hi please"}],
                "max_tokens": 8}
        sbody = {**body, "stream": True}
        hdrs = {"Authorization": "Bearer bench"}
        direct_url = direct_base + "/v1/chat/completions"
        wp_url = wp_base + "/v1/chat/completions"

        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            r = await client.post(wp_url, json=body, headers=hdrs)
            assert r.status_code == 200, f"waypoint sanity: {r.status_code} {r.text}"
            r = await client.post(direct_url, json=body)
            assert r.status_code == 200, f"direct sanity: {r.status_code} {r.text}"

            # warmup both paths
            for _ in range(5):
                await client.post(direct_url, json=body)
                await client.post(wp_url, json=body, headers=hdrs)

            direct_ms, wp_ms = [], []
            for _ in range(60):
                t0 = time.perf_counter()
                r = await client.post(direct_url, json=body)
                direct_ms.append((time.perf_counter() - t0) * 1e3)
                assert r.status_code == 200
                t0 = time.perf_counter()
                r = await client.post(wp_url, json=body, headers=hdrs)
                wp_ms.append((time.perf_counter() - t0) * 1e3)
                assert r.status_code == 200

            async def first_chunk_ms(url: str, hdr: dict) -> float:
                t0 = time.perf_counter()
                async with client.stream("POST", url, json=sbody, headers=hdr) as r:
                    async for line in r.aiter_lines():
                        if line.startswith("data:"):
                            return (time.perf_counter() - t0) * 1e3
                raise RuntimeError("no SSE data line")

            for _ in range(5):
                await first_chunk_ms(direct_url, {})
                await first_chunk_ms(wp_url, hdrs)
            d_fc, w_fc = [], []
            for _ in range(40):
                d_fc.append(await first_chunk_ms(direct_url, {}))
                w_fc.append(await first_chunk_ms(wp_url, hdrs))

        print(f"  non-streaming, direct      : median {med(direct_ms):6.2f} ms   p95 {p95(direct_ms):6.2f} ms")
        print(f"  non-streaming, via Waypoint: median {med(wp_ms):6.2f} ms   p95 {p95(wp_ms):6.2f} ms")
        delta = [w - d for w, d in zip(wp_ms, direct_ms)]
        print(f"  => Waypoint delta          : median {med(delta):6.2f} ms   p95 {p95(delta):6.2f} ms")
        print(f"  streaming first chunk, direct      : median {med(d_fc):6.2f} ms")
        print(f"  streaming first chunk, via Waypoint: median {med(w_fc):6.2f} ms")
        dfc = [w - d for w, d in zip(w_fc, d_fc)]
        print(f"  => first-chunk delta              : median {med(dfc):6.2f} ms   p95 {p95(dfc):6.2f} ms")

        # context: how big is this vs real generation on the actual fleet?
        for label, secs in (("300 tokens on pc  (~280 tok/s)", 300 / 280),
                            ("300 tokens on s1  (~85 tok/s)", 300 / 85),
                            ("300 tokens on s2  (~35 tok/s)", 300 / 35)):
            print(f"  context: {label:32s} = {secs:5.2f} s generation;"
                  f" delta is {med(delta) / 1e3 / secs * 100:.3f}% of it")
    finally:
        for srv, th, _ in servers:
            srv.should_exit = True
            th.join(timeout=5)


def main() -> None:
    bench_micro()
    asyncio.run(bench_e2e())


if __name__ == "__main__":
    main()