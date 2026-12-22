"""Proxy pipeline (wp/proxy.py) against real fake engines over local HTTP.

Covers: alias resolution, ETA routing end-to-end, failover BEFORE output,
no-failover AFTER output, overrun watchdog, stickiness, cancellation,
capability filtering, learning, and the passive prober wiring.
"""
import asyncio
import json
import socket
import time

import pytest

from conftest import mk_job, mk_proxy, mk_state
from wp.backends import InFlightHandle, Prober, State
from wp.config import Config, Settings
from wp.proxy import estimate_tokens, needs_vision, predict_output_len, session_key
from wp.router import Router
from wp.stats import Learner

MODEL = "fake-model"


def chat_body(**kw):
    body = {"model": kw.pop("model", MODEL),
            "messages": [{"role": "user", "content": "say hi please"}],
            "max_tokens": 32}
    body.update(kw)
    return body


def dead_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def build(fake_launcher, tmp_path, specs, prober=None, **settings_kw):
    """specs: list of dicts {id, handle|dead, state, **Backend kwargs}."""
    states = {}
    for spec in specs:
        spec = dict(spec)
        sid = spec.pop("id")
        handle = spec.pop("handle", None)
        dead = spec.pop("dead", False)
        st_seed = spec.pop("state", State.ONLINE_LOADED)
        url = f"http://127.0.0.1:{dead_port()}/v1" if dead else handle.base_url + "/v1"
        st = mk_state(sid, base_url=url, models=[MODEL], **spec)
        st.state = st_seed
        states[sid] = st
    settings = dict(stickiness_ttl_s=900, **settings_kw)
    proxy = mk_proxy(states, tmp_path, prober=prober, **settings)
    return proxy, states


async def collect(stream):
    return b"".join([chunk async for chunk in stream])


# ---------- pure helpers ----------

def test_estimate_tokens_and_vision():
    body = {"messages": [
        {"role": "user", "content": "a" * 400},
        {"role": "user", "content": [
            {"type": "text", "text": "b" * 40},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]},
    ]}
    assert estimate_tokens(body) == 400 // 4 + 40 // 4 + 768 // 4
    assert needs_vision(body)
    assert not needs_vision({"messages": [{"role": "user", "content": "hi"}]})


def test_session_key_explicit_header_wins():
    body = {"messages": [{"role": "user", "content": "x"}]}
    k1 = session_key(body, {"x-waypoint-session": "sess-42"})
    k2 = session_key({"messages": [{"role": "user", "content": "totally different"}]},
                     {"x-waypoint-session": "sess-42"})
    assert k1 == k2 == "sess-42"
    k3 = session_key(body, {})
    assert k3 != k1 and len(k3) == 16


def test_predict_output_len():
    """Learned mean beats a huge client cap; the cap still bounds smaller
    learned means; nothing learned -> the cap, else the configured default."""
    assert predict_output_len([200.0, 0.0], {"max_tokens": 32768}, 400) == 200.0
    assert predict_output_len([500.0], {"max_tokens": 32}, 400) == 32.0
    assert predict_output_len([0.0], {"max_tokens": 32768}, 400) == 32768.0
    assert predict_output_len([], {}, 400) == 400.0
    assert predict_output_len([80.0], {"max_completion_tokens": 1000}, 400) == 80.0


def test_predict_output_len_junk_caps():
    """0.3.6: junk max_tokens (string, dict, NaN, Infinity) used to crash
    with ValueError/TypeError or poison the ETA with NaN; all must fall back
    to the learned mean / configured default instead."""
    assert predict_output_len([200.0], {"max_tokens": "lots"}, 400) == 200.0
    assert predict_output_len([200.0], {"max_tokens": {"n": 1}}, 400) == 200.0
    assert predict_output_len([200.0], {"max_tokens": float("nan")}, 400) == 200.0
    assert predict_output_len([0.0], {"max_tokens": float("inf")}, 400) == 400.0
    # valid caps still behave exactly as before
    assert predict_output_len([200.0], {"max_tokens": 100}, 400) == 100.0


def test_token_helpers_tolerate_junk_shapes():
    """0.3.6: non-list messages / non-dict entries used to AttributeError
    inside estimate_tokens/needs_vision/session_key (500 + connection reset);
    junk must be skipped, real content still counted."""
    assert estimate_tokens({"messages": ["hi", 42, None]}) == 1
    assert estimate_tokens({"messages": "not a list"}) == 1
    assert estimate_tokens({}) == 1
    assert estimate_tokens({"messages": [{"content": 123},
                                         {"content": [{"type": "text", "text": 5}]}]}) == 1
    assert not needs_vision({"messages": ["hi"]})
    assert not needs_vision({"messages": "x"})
    assert not needs_vision({})
    assert estimate_tokens({"messages": [{"content": "abcdefgh"}]}) == 2
    assert estimate_tokens({"messages": [{"content": [{"type": "text",
                                                       "text": "abcdefgh"}]}]}) == 2
    assert needs_vision({"messages": [{"content": [{"type": "image_url"}]}]})
    # stickiness key survives junk too
    assert session_key({"messages": "x"}, {})
    assert session_key({}, {})


async def test_resolve_model(fake_launcher, tmp_path):
    a = fake_launcher()
    proxy, _ = build(fake_launcher, tmp_path,
                     [{"id": "a", "handle": a}], default_model="default-x")
    assert proxy.resolve_model("auto") == ("default-x", "auto")
    assert proxy.resolve_model("fast") == ("default-x", "fast")
    assert proxy.resolve_model("real-model") == ("real-model", None)
    # no default: single distinct model across backends is inferable
    proxy.config.settings.default_model = ""
    proxy.config.backends[0].models = ["only-model"]
    assert proxy.resolve_model("fast") == ("only-model", "fast")
    # ambiguous + no default => unresolvable => 400 at chat()
    proxy.config.backends[0].models = ["m1", "m2"]
    assert proxy.resolve_model("auto") == ("", "auto")
    res = await proxy.chat(chat_body(model="auto"), {})
    assert res.status_code == 400
    await proxy.aclose()


async def test_model_alias_maps_client_name_to_wire_id(fake_launcher, tmp_path):
    """Heterogeneous fleet: one client-facing name reaches boxes with different
    wire ids; the wire name (not the client name) hits the engine; the wire id
    itself is not a client-facing name."""
    a = fake_launcher(decode_tps=35)
    b = fake_launcher(decode_tps=300)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 35,
         "serves": {"unified": "wire-a"}},
        {"id": "b", "handle": b, "seed_decode_tps": 300,
         "serves": {"unified": "wire-b"}},
    ])
    # capability filtering works on client-facing names
    job = mk_job("r1", model="unified")
    assert {st.id for st in proxy.capable_states(job)} == {"a", "b"}
    # ... and wire ids are invisible to clients
    assert proxy.capable_states(mk_job("r2", model="wire-a")) == []

    # "fast" alias deterministically picks b (300 tok/s seed) -> wire-b on the wire
    res = await proxy.chat(chat_body(model="fast"), {})
    assert res.status_code == 200 and res.backend_id == "b"
    assert json.loads(res.body)["model"] == "wire-b"

    # explicit session sticks; whichever box answers, the wire name is mapped
    res = await proxy.chat(chat_body(model="unified",
                                     messages=[{"role": "user", "content": "q"}]),
                           {"x-waypoint-session": "sx"})
    assert res.status_code == 200 and res.backend_id in ("a", "b")
    got = json.loads(res.body)["model"]
    assert got == {"a": "wire-a", "b": "wire-b"}[res.backend_id]
    await proxy.aclose()


# ---------- routing + happy path ----------

async def test_nonstream_chat_routes_and_learns(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=35)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300},
        {"id": "b", "handle": b, "seed_decode_tps": 35},
    ])
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 200
    assert res.backend_id == "a"                    # fastest warm box
    payload = json.loads(res.body)
    assert payload["choices"][0]["finish_reason"] == "stop"
    learned = proxy.learner.get("a")
    assert learned.decode_tps > 0 and learned.n_samples == 1
    await proxy.aclose()


async def test_auto_uses_eta_not_seed_order(fake_launcher, tmp_path):
    """Idle fast box with a big cold load must LOSE to a warm slow box for a
    short request - end-to-end through the proxy."""
    a = fake_launcher(decode_tps=270, cold_load_s=30, start_loaded=False)
    b = fake_launcher(decode_tps=35)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "pc", "handle": a, "seed_decode_tps": 270, "seed_cold_load_s": 30,
         "state": State.ONLINE_IDLE},
        {"id": "s2", "handle": b, "seed_decode_tps": 35, "state": State.ONLINE_LOADED},
    ])
    res = await proxy.chat(chat_body(), {})
    assert res.backend_id == "s2", "cold-load pricing failed end-to-end"
    await proxy.aclose()


async def test_nonstream_cold_dispatch_records_cold_sample(fake_launcher, tmp_path):
    """A non-stream request dispatched to an idle engine: the wake must be
    split off (via learned/seed rates) into cold_load_s, not smeared across
    the decode estimate - the old code folded a whole wake into one sample
    and reported ~20 tok/s for a 150 tok/s engine."""
    a = fake_launcher(decode_tps=150, cold_load_s=1.5, start_loaded=False)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 150,
         "state": State.ONLINE_IDLE},
    ])
    res = await proxy.chat(chat_body(max_tokens=32), {})
    assert res.status_code == 200 and res.backend_id == "a"
    learned = proxy.learner.get("a")
    assert learned.n_cold_obs == 1, "cold wake not recorded from non-stream"
    assert 1.0 <= learned.cold_load_s <= 2.5
    assert learned.decode_tps > 100, "wake time still poisoning the decode estimate"
    await proxy.aclose()


async def test_learned_output_length_beats_client_cap(fake_launcher, tmp_path):
    """ETA regression: one client asking max_tokens=32768 used to make every
    ETA ~32768/decode_tps (~5 minutes) even though real responses run ~200
    tokens. The learned mean (capped by max_tokens) must drive the ETA."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path,
                     [{"id": "a", "handle": a, "seed_decode_tps": 100}])
    proxy.learner.record_request("a", prompt_tokens=100, output_tokens=200,
                                 prefill_s=0.05, decode_s=2.0)   # learned: ~200 tok
    res = await proxy.chat(chat_body(max_tokens=32768), {})
    assert res.status_code == 200
    d = proxy.router.decisions[-1]
    # 200 tok @ 100 tok/s + a whisker of prefill - NOT 32768/100 = 328 s
    assert d["eta_s"] < 10.0, f"ETA used the raw client cap: {d}"
    await proxy.aclose()


# ---------- capability filtering ----------

async def test_vision_request_skips_blind_backend(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=500)
    b = fake_launcher(decode_tps=10)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 500, "vision": False},
        {"id": "b", "handle": b, "seed_decode_tps": 10, "vision": True},
    ])
    body = chat_body(messages=[{"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,xx"}}]}])
    res = await proxy.chat(body, {})
    assert res.backend_id == "b"
    await proxy.aclose()


async def test_tools_request_skips_toolless_backend(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=500)
    b = fake_launcher(decode_tps=10)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 500, "tools": False},
        {"id": "b", "handle": b, "seed_decode_tps": 10, "tools": True},
    ])
    tools = [{"type": "function", "function": {"name": "get_weather",
                                               "parameters": {}}}]
    res = await proxy.chat(chat_body(tools=tools), {})
    assert res.backend_id == "b"
    await proxy.aclose()


# ---------- failover BEFORE output ----------

async def test_failover_on_http_500(fake_launcher, tmp_path, http_client):
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=35)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300},
        {"id": "b", "handle": b, "seed_decode_tps": 35},
    ])
    await a.lever(http_client, fail_next=1)
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 200
    assert res.backend_id == "b"
    assert a.engine.requests_failed == 1
    assert b.engine.requests_started == 1
    assert states["a"].active == [], "slot leaked on the failed backend"
    await proxy.aclose()


async def test_failover_on_connection_refused(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=35)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "dead", "dead": True, "seed_decode_tps": 1000},   # wins ETA if alive
        {"id": "a", "handle": a, "seed_decode_tps": 35},
    ])
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 200
    assert res.backend_id == "a"
    await proxy.aclose()


async def test_connect_failure_marks_backend_offline_via_prober(fake_launcher, tmp_path):
    st_dead = mk_state("dead", base_url=f"http://127.0.0.1:{dead_port()}/v1",
                       models=[MODEL], seed_decode_tps=1000)
    st_dead.state = State.ONLINE_LOADED
    a = fake_launcher(decode_tps=35)
    st_a = mk_state("a", base_url=a.base_url + "/v1", models=[MODEL],
                    seed_decode_tps=35)
    st_a.state = State.ONLINE_LOADED
    states = {"dead": st_dead, "a": st_a}

    prober = Prober(states, interval=60, timeout=0.9, strikes=2)
    cfg = Config(settings=Settings(), backends=[st_dead.backend, st_a.backend])
    learner = Learner(str(tmp_path / "stats.db"))
    router = Router(cfg, states, learner, max_queue_wait_s=5)
    from wp.proxy import Proxy
    proxy = Proxy(cfg, states, router, learner, prober=prober)

    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 200 and res.backend_id == "a"
    assert st_dead.state == State.OFFLINE, \
        "connect-level failure must mark the backend offline immediately"
    await proxy.aclose()


async def test_exhausted_retries_returns_502_fast(fake_launcher, tmp_path, http_client):
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=200)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300},
        {"id": "b", "handle": b, "seed_decode_tps": 200},
    ], queue_max_wait_s=2.0)
    await a.lever(http_client, fail_next=1)
    await b.lever(http_client, fail_next=1)
    t0 = time.time()
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 502
    assert res.note == "exhausted-retries"
    assert time.time() - t0 < 2.0, "should fail fast, not sit in the queue"
    await proxy.aclose()


async def test_no_capable_backend_fails_fast(fake_launcher, tmp_path):
    a = fake_launcher()
    proxy, _ = build(fake_launcher, tmp_path,
                     [{"id": "a", "handle": a}], queue_max_wait_s=3.0)
    res = await proxy.chat(chat_body(model="some-other-model"), {})
    assert res.status_code in (400, 503)
    await proxy.aclose()


async def test_stream_overrun_watchdog_fails_over(fake_launcher, tmp_path, http_client):
    """Backend accepts but never answers: the TTFT watchdog (not the global
    request timeout) must trigger failover."""
    a = fake_launcher(decode_tps=100)
    b = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
        {"id": "b", "handle": b, "seed_decode_tps": 100},
    ], request_timeout_s=8.0)                 # long: the watchdog must fire first
    await a.lever(http_client, stall=True)
    t0 = time.time()
    res = await proxy.chat(chat_body(stream=True), {})
    elapsed = time.time() - t0
    assert res.status_code == 200
    assert res.backend_id == "b"
    assert elapsed < 5.0, f"watchdog took {elapsed:.1f}s (must be ~TTFT+grace)"
    body = await collect(res.stream)
    assert b"data:" in body
    await proxy.aclose()


async def test_retry_waits_for_slot_instead_of_reusing_stale_dispatch(
        fake_launcher, tmp_path, http_client):
    """Regression (live 03:05 cascade + queue deadlock): when the best
    backend fails pre-output and no other slot is free at that instant, the
    retry must WAIT in the router queue and dispatch elsewhere when a slot
    frees. The buggy version re-attached the stale dispatch (same backend,
    already-expired TTFT handle) => instant watchdog overrun, no failover,
    502 after attempts ~170ms apart."""
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300},   # wins ETA first
        {"id": "b", "handle": b, "seed_decode_tps": 100},
    ], queue_max_wait_s=10.0)
    await a.lever(http_client, stall=True)

    # b is full: another live request holds its only slot (the live zombie
    # condition that made the stale-dispatch path reachable in production)
    zombie = InFlightHandle(rid="other-request", dispatched_at=time.time(),
                            eta_total_s=60.0)
    states["b"].active.append(zombie)

    async def free_b_later():
        await asyncio.sleep(4.0)           # after attempt 1's watchdog kill
        zombie.done = True
        states["b"].active.remove(zombie)
        await proxy.router.on_event("slot_freed")

    releaser = asyncio.create_task(free_b_later())
    res = await proxy.chat(chat_body(stream=True), {})
    await releaser
    assert res.status_code == 200
    assert res.backend_id == "b", "retry must fail over, not re-use the stale dispatch"
    assert states["a"].active == [], "failed attempt must not leak its slot"
    body = await collect(res.stream)
    assert b"data:" in body
    await proxy.aclose()


async def test_stream_teardown_releases_slot_even_if_finish_fails(
        fake_launcher, tmp_path, monkeypatch):
    """Regression (zombie active=1): slot release must not depend on any
    await surviving - if the async bookkeeping raises (or a disconnect
    cancellation lands mid-teardown), the handle must already be gone from
    st.active, or the box stays 'full' forever and the queue deadlocks."""
    a = fake_launcher(decode_tps=20)       # slow stream: still running when we bail
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 20},
    ])
    res = await proxy.chat(chat_body(stream=True, max_tokens=64), {})
    assert res.status_code == 200
    await res.stream.__anext__()           # first token relayed: slot is held
    assert states["a"].active, "dispatched stream must hold its slot"

    async def broken_finish(job):
        raise RuntimeError("bookkeeping exploded")
    monkeypatch.setattr(proxy.router, "finish", broken_finish)

    await res.stream.aclose()              # client walks away; must not raise
    assert states["a"].active == [], "slot leaked: teardown lost the release"
    await proxy.aclose()


# ---------- NO failover AFTER output ----------

async def test_midstream_abort_terminates_without_failover(fake_launcher, tmp_path,
                                                           http_client):
    a = fake_launcher(decode_tps=100)
    b = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
        {"id": "b", "handle": b, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, mid_stream_fail_after=5)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    body = await collect(res.stream)
    text = body.decode(errors="replace")
    lines = [l for l in text.split("\n") if l.startswith("data:")]
    assert len(lines) >= 3, f"expected several early tokens before abort, got {len(lines)}"
    contents = [json.loads(l[len("data: "):])["choices"][0]["delta"].get("content")
                for l in lines]
    assert contents[0] == "lorem", f"first relayed token wrong: {contents[0]!r}"
    assert all(c for c in contents), f"every relayed chunk must carry a token: {contents}"
    assert '"finish_reason": "stop"' not in text, "aborted stream must not complete"
    assert b.engine.requests_started == 0, "failover after output is forbidden"
    assert a.engine.requests_failed >= 1
    assert states["a"].active == [], "slot must be freed after aborted stream"
    await proxy.aclose()


# ---------- streaming ----------

async def test_stream_relay_and_learning(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=200)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 200},
    ])
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200 and res.backend_id == "a"
    body = await collect(res.stream)
    lines = [l for l in body.decode().split("\n") if l.startswith("data:")]
    assert len(lines) > 5
    payload = json.loads(lines[-1][len("data: "):])
    assert payload["choices"][0]["finish_reason"] == "stop"
    learned = proxy.learner.get("a")
    assert learned.n_samples == 1 and learned.out_tokens_mean > 0
    assert states["a"].active == []
    await proxy.aclose()


async def test_stream_heartbeats_not_tokens_not_ttft(fake_launcher, tmp_path,
                                                     http_client):
    """Regression: keep-alive comments and empty-delta chunks must be relayed
    but must NOT count toward output length nor masquerade as the first
    token. Live-trial symptoms: inflated token counts, and a heartbeat at
    t=0 making a 600-token prompt look 'processed' in ~0 s."""
    a = fake_launcher(decode_tps=200)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 200},
    ])
    await a.lever(http_client, noise=True)
    body = chat_body(stream=True,
                     messages=[{"role": "user", "content": "remember me " * 200}])
    res = await proxy.chat(body, {})
    assert res.status_code == 200
    collected = await collect(res.stream)
    assert b": keep-alive" in collected, "heartbeats must still be relayed"
    learned = proxy.learner.get("a")
    # content chunks only: one per word of "lorem ipsum " * 32 (fake engine)
    expected = len(("lorem ipsum " * 32).split(" "))
    assert learned.out_tokens_mean == pytest.approx(expected)
    # the 600-token prompt really took ~0.3 s to prefill: the learned rate
    # must be plausible, not the heartbeat-fuelled 60k+ tok/s of old code
    assert 500.0 < learned.prefill_tps < 5000.0, learned.prefill_tps
    await proxy.aclose()


# ---------- stickiness ----------

async def test_sticky_session_gets_cache_discount(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=100)
    b = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "seed_prefill_tps": 100},
        {"id": "b", "handle": b, "seed_decode_tps": 100, "seed_prefill_tps": 100},
    ])
    body = chat_body(messages=[{"role": "user", "content": "remember me " * 200}])
    r1 = await proxy.chat(body, {})
    assert r1.status_code == 200
    r2 = await proxy.chat(body, {})
    assert r2.backend_id == r1.backend_id
    reason = proxy.router.decisions[-1]["reason"]
    assert "cached prompt saves" in reason, f"sticky discount missing: {reason}"
    await proxy.aclose()


async def test_explicit_session_header_routes_to_same_backend(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=100)
    b = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "seed_prefill_tps": 100},
        {"id": "b", "handle": b, "seed_decode_tps": 100, "seed_prefill_tps": 100},
    ])
    r1 = await proxy.chat(chat_body(), {"x-waypoint-session": "chat-7"})
    r2 = await proxy.chat(chat_body(messages=[{"role": "user",
                                              "content": "different text " * 100}]),
                          {"x-waypoint-session": "chat-7"})
    assert r2.backend_id == r1.backend_id
    await proxy.aclose()


# ---------- aliases ----------

async def test_alias_fast_picks_fastest(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=35)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300},
        {"id": "b", "handle": b, "seed_decode_tps": 35},
    ], default_model=MODEL)
    res = await proxy.chat(chat_body(model="fast"), {})
    assert res.backend_id == "a"
    await proxy.aclose()


async def test_alias_best_uses_user_order_then_quality(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=35)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300, "quality": 1},
        {"id": "b", "handle": b, "seed_decode_tps": 35, "quality": 9},
    ], default_model=MODEL)
    res = await proxy.chat(chat_body(model="best"), {})
    assert res.backend_id == "b"                    # quality fallback
    proxy.config.settings.best_order = ["a"]
    res2 = await proxy.chat(chat_body(model="best"), {})
    assert res2.backend_id == "a"                   # user order wins
    await proxy.aclose()


async def test_alias_dispatch_frees_slot_and_avoids_failure(fake_launcher, tmp_path,
                                                            http_client):
    """Regression: alias dispatch must (a) clean its InFlightHandle on retry,
    (b) not re-pick a backend that already failed this request."""
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=35)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300},
        {"id": "b", "handle": b, "seed_decode_tps": 35},
    ], default_model=MODEL)
    await a.lever(http_client, fail_next=1)
    res = await proxy.chat(chat_body(model="fast"), {})
    assert res.status_code == 200
    assert res.backend_id == "b", "alias retry must skip the failed backend"
    assert states["a"].active == [], "alias path leaked an InFlightHandle"
    assert states["b"].active == []
    await proxy.aclose()


# ---------- cancellation ----------

async def test_client_cancel_while_queued_cleans_up(fake_launcher, tmp_path):
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    states["a"].active.append(InFlightHandle("other", time.time(), 999.0))
    task = asyncio.create_task(proxy.chat(chat_body(), {}))
    while not proxy.router.waiting:
        await asyncio.sleep(0.01)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    await asyncio.sleep(0.05)
    assert proxy.router.waiting == [], "cancelled chat leaked a queued job"
    assert len(states["a"].active) == 1, "must not touch the other in-flight job"
    await proxy.aclose()