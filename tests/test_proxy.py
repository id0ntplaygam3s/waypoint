"""Proxy pipeline (wp/proxy.py) against real fake engines over local HTTP.

Covers: alias resolution, ETA routing end-to-end, failover BEFORE output,
no-failover AFTER output, overrun watchdog, stickiness, cancellation,
capability filtering, learning, and the passive prober wiring.
"""
import asyncio
import json
import socket
import time

import httpx
import pytest

from conftest import mk_job, mk_proxy, mk_state
from wp.backends import InFlightHandle, Prober, State
from wp.config import Config, Settings
from wp.proxy import (_cached_prompt_tokens, _generated_token_counts,
                      _ttft_deadline, client_gen_cap, estimate_tokens,
                      fleet_out_pred, needs_vision, predict_output_len,
                      session_key, _sse_chunk_content, _sse_chunk_finished,
                      _sse_chunk_reasoning, _usage_counts)
from wp.router import Router
from wp.stats import LEN_WINDOW_N, Learner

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


def test_client_gen_cap_parses_and_guards():
    """0.6.9: the context gate needs the client's hard cap. Junk shapes and
    non-finite values (NaN/Infinity parse as JSON in Python) count as unset,
    exactly like the ETA cap parsing this was factored out of."""
    assert client_gen_cap({"max_tokens": 4096}) == 4096
    assert client_gen_cap({"max_completion_tokens": 2048}) == 2048
    # max_tokens wins over max_completion_tokens
    assert client_gen_cap({"max_tokens": 100, "max_completion_tokens": 200}) == 100
    assert client_gen_cap({}) == 0.0
    assert client_gen_cap({"max_tokens": 0}) == 0.0
    assert client_gen_cap({"max_tokens": "lots"}) == 0.0
    assert client_gen_cap({"max_tokens": float("nan")}) == 0.0
    assert client_gen_cap({"max_tokens": float("inf")}) == 0.0


def test_usage_counts_rejects_nonfinite():
    """Hunter finding D: Python json.loads parses the bare Infinity literal
    (Python engines emit json.dumps(float("inf")) that way). int(inf) raises
    OverflowError - NaN was already caught (ValueError) but Infinity escaped
    every guard downstream: bare 500 raised past router.finish, a leaked
    in-flight slot and follow-on 502s after the full queue wait. Junk in,
    None out."""
    total, visible, prompt = _usage_counts({"completion_tokens": float("inf"),
                                            "prompt_tokens": 10})
    assert (total, visible, prompt) == (None, None, 10)
    assert _usage_counts({"completion_tokens": float("nan")}) == (None, None, None)
    # the exact wire shape: Infinity literal parsed by json.loads
    assert _usage_counts(json.loads('{"completion_tokens": Infinity}')) == (None, None, None)


def test_session_key_explicit_header_wins():
    body = {"messages": [{"role": "user", "content": "x"}]}
    k1 = session_key(body, {"x-waypoint-session": "sess-42"})
    k2 = session_key({"messages": [{"role": "user", "content": "totally different"}]},
                     {"x-waypoint-session": "sess-42"})
    assert k1 == k2 == "sess-42"
    k3 = session_key(body, {})
    assert k3 != k1 and len(k3) == 16


def test_predict_output_len():
    """Learned estimate beats a huge client cap; the cap still bounds
    smaller learned estimates; nothing learned -> the cap, else the
    configured default."""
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


def test_predict_output_len_aggregates_by_median():
    """0.5.0 workstream B: the fleet aggregation is the MEDIAN across
    backends, not the mean - one box's contaminated or thin estimate must
    not drag the fleet's ETA (the same outlier resistance the per-backend
    window has, applied one layer up)."""
    # the mean would say 1133.3; the median says 300
    assert predict_output_len([100.0, 300.0, 3000.0], {}, 400) == 300.0
    # zeros (nothing learned on a box) stay excluded, as before
    assert predict_output_len([0.0, 500.0, 0.0], {}, 400) == 500.0
    # two learned backends: the midpoint (stable, symmetric)
    assert predict_output_len([600.0, 800.0], {}, 400) == 700.0


class _LenLearner:
    """Stub: gen_len_estimate lookups from a fixed table (missing = 0)."""

    def __init__(self, ests):
        self.ests = ests

    def gen_len_estimate(self, backend_id, *, fallback):
        return self.ests.get(backend_id, 0.0)


class _LenState:
    def __init__(self, bid):
        self.id = bid


def _len_states(*ids):
    return {i: _LenState(i) for i in ids}


def test_fleet_out_pred_sticky_priced_on_sticky_box():
    """0.6.6: a sticky session is priced on ITS backend's learned length,
    not the fleet median - the median only reflects boxes receiving
    traffic, and stale quiet boxes drag it toward short generations (the
    live eta_ratio 2.4-3.2 diagnosis)."""
    learner = _LenLearner({"a": 900.0, "b": 256.0, "c": 256.0})
    states = _len_states("a", "b", "c")
    assert fleet_out_pred(learner, states, "a", {}, 400) == 900.0
    # non-sticky: unchanged fleet-median behaviour
    assert fleet_out_pred(learner, states, "", {}, 400) == 256.0


def test_fleet_out_pred_sticky_without_evidence_falls_back():
    """A sticky box with no length estimate (empty window, or a box the
    learner never saw) must not zero the ETA: fall back to the fleet
    median exactly as before."""
    learner = _LenLearner({"a": 0.0, "b": 256.0, "c": 256.0})
    states = _len_states("a", "b", "c")
    # sticky "a" learned nothing -> fleet median [0, 256, 256] -> 256
    # (had the 0 been used, predict_output_len would return the default)
    assert fleet_out_pred(learner, states, "a", {}, 400) == 256.0
    # sticky box the learner never saw at all -> same fallback
    assert fleet_out_pred(learner, states, "zzz", {}, 400) == 256.0


def test_fleet_out_pred_sticky_cap_and_default():
    """The client's max_tokens still caps the sticky estimate, and an
    entirely unlearned fleet still falls to the configured default."""
    learner = _LenLearner({"a": 900.0, "b": 256.0})
    states = _len_states("a", "b")
    assert fleet_out_pred(learner, states, "a", {"max_tokens": 300},
                          400) == 300.0
    empty = _LenLearner({})
    assert fleet_out_pred(empty, states, "a", {}, 400) == 400.0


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


async def test_wake_split_prices_prefill_on_uncached_work(fake_launcher, tmp_path,
                                                          http_client, monkeypatch):
    """0.5.0 workstream C (wire path): a non-stream request wakes an idle
    engine AND lands mostly on the prompt cache. The wake split must price
    the prefill side on the UNCACHED remainder, not the full prompt: the
    full-prompt estimate over-charges prefill time, hides the wake residue
    and feeds the rate EWMA a window that is mostly wake (the live s2
    under-learning, ~308 tok/s learned against ~470-506 engine truth).
    600-token prompt, 400 cached -> prefill side ~200/2000 = 0.1 s; the
    full-prompt estimate would say 0.3 s and the wake would leak in."""
    a = fake_launcher(decode_tps=100, cold_load_s=1.5, start_loaded=False)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "seed_prefill_tps": 2000,
         "state": State.ONLINE_IDLE},
    ])
    await a.lever(http_client, cached_tokens=400)
    seen = {}
    orig = proxy.learner.record_request

    def spy(backend_id, **kw):
        seen.update(kw)
        return orig(backend_id, **kw)

    monkeypatch.setattr(proxy.learner, "record_request", spy)
    big = chat_body(messages=[{"role": "user", "content": "remember me " * 200}])
    res = await proxy.chat(big, {})                    # non-stream: usage in body
    assert res.status_code == 200
    assert seen.get("cached_tokens") == 400
    # the prefill side is the uncached work at the seed rate: ~0.1 s,
    # NOT the 0.3 s the full-prompt estimate would claim
    assert seen["prefill_s"] < 0.2, f"wake leaked into prefill: {seen['prefill_s']}"
    # the wake residue landed on the cold sample, not on prefill/decode
    assert proxy.learner.get("a").n_cold_obs == 1
    assert 1.2 <= proxy.learner.get("a").cold_load_s <= 2.2, \
        proxy.learner.get("a").cold_load_s
    await proxy.aclose()


async def test_stream_wake_split_uses_engine_scale_prompt(fake_launcher, tmp_path,
                                                          http_client, monkeypatch):
    """0.6.5 unit fix (stream wake-split): cached_tokens is ENGINE-scale, so
    the work must be netted from the ENGINE-reported prompt count. The old
    code subtracted it from the raw chars/4 estimate, which underflows the
    work to 0 whenever the tokenizer ratio exceeds ~1 - and the whole TTFT
    then folds into cold_load_s (a live 92.7 s "cold load"). Engine
    reports 540 (factor 1.8 over the 300-token estimate), 400 cached: old
    code 300 - 400 -> 0 work -> prefill priced at ~0; new code works on
    540 - 400 = 140 and prices the real prefill window."""
    a = fake_launcher(decode_tps=100, cold_load_s=1.5, start_loaded=False)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "seed_prefill_tps": 2000,
         "state": State.ONLINE_IDLE},
    ])
    await a.lever(http_client, usage_in_stream=True, prompt_report_factor=1.8,
                  cached_tokens=400)
    seen = {}
    orig = proxy.learner.record_request

    def spy(backend_id, **kw):
        seen.update(kw)
        return orig(backend_id, **kw)

    monkeypatch.setattr(proxy.learner, "record_request", spy)
    big = chat_body(stream=True,
                    messages=[{"role": "user", "content": "remember me " * 100}])
    res = await proxy.chat(big, {})
    assert res.status_code == 200
    await collect(res.stream)
    # engine-scale prompt count travels through, and the work SURVIVES the
    # cache subtraction: the prefill side is priced on real work, NOT ~0
    assert seen["prompt_tokens"] == 540            # int(300 * 1.8) report
    assert seen["cached_tokens"] == 400
    assert seen["prefill_s"] > 0.05, f"work underflowed: {seen['prefill_s']}"
    # the wake still lands on the cold sample (TTFT ~1.5 s wake + ~0.15 s
    # engine prefill), not smeared across prefill
    assert proxy.learner.get("a").n_cold_obs == 1
    assert 1.2 <= proxy.learner.get("a").cold_load_s <= 2.2, \
        proxy.learner.get("a").cold_load_s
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


async def test_overrun_kill_teaches_the_learner(fake_launcher, tmp_path,
                                                http_client):
    """0.4.1 fix 3 (censored-overrun learning): the TTFT watchdog kill is
    INFORMATION - the backend provably did not process the prompt within
    the window, bounding its true prefill speed from above. 0.4.0 threw
    the kill away, so a poisoned prior never self-corrected (live fleet:
    s2 learned 1505 tok/s, ran ~500, every request overran into the
    cancel/retry pile-up)."""
    a = fake_launcher(decode_tps=100)
    b = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300},   # wins ETA first
        {"id": "b", "handle": b, "seed_decode_tps": 100},
    ], request_timeout_s=8.0)
    # s2-shaped poisoned prior, planted deterministically
    proxy.learner.get("a").prefill_tps = 1500.0
    await a.lever(http_client, stall=True)
    res = await proxy.chat(
        chat_body(stream=True,
                  messages=[{"role": "user", "content": "remember me " * 200}]),
        {})
    assert res.status_code == 200
    assert res.backend_id == "b", "the kill must fail over as before"
    learned = proxy.learner.get("a")
    # window ~= 600 tok / 1500 tok/s prefill + 3 s floor grace ~= 3.4 s
    #   -> censored bound ~= 176 tok/s; one alpha step from 1500 lands
    # strictly below the poisoned value and strictly above the bound (a
    # correction step, not a jump onto the censored number).
    assert learned.prefill_tps < 1500.0
    assert learned.prefill_tps > 150.0
    await proxy.aclose()


async def test_idle_dispatch_kill_does_not_teach_prefill(fake_launcher,
                                                         tmp_path,
                                                         http_client):
    """The guard on fix 3: an IDLE backend's kill conflates cold load with
    prefill (the wake folds into the window). Teaching prefill speed from
    it would punish a healthy box for its wake-up time - warm dispatches
    only."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "state": State.ONLINE_IDLE},
    ], request_timeout_s=8.0)
    proxy.learner.get("a").prefill_tps = 1500.0
    await a.lever(http_client, stall=True)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 502, "single backend, killed, then avoided"
    assert "overrun" in res.body.decode()
    assert proxy.learner.get("a").prefill_tps == 1500.0, "idle kill must not teach"
    await proxy.aclose()


async def test_swap_dispatch_kill_does_not_teach_prefill(fake_launcher,
                                                         tmp_path,
                                                         http_client):
    """0.8.3: a model-swap dispatch is priced cold (evict + reload before
    the first token), so its watchdog kill conflates the swap with prefill
    exactly like an idle backend's - warm dispatches only."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a},
    ], request_timeout_s=8.0)
    states["a"].residency_known = True
    states["a"].loaded_model = "some-other-model"   # wire mismatch -> swap
    proxy.learner.get("a").prefill_tps = 1500.0
    await a.lever(http_client, stall=True)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 502, "single backend, killed, then avoided"
    assert "overrun" in res.body.decode()
    assert proxy.learner.get("a").prefill_tps == 1500.0, "swap kill must not teach"
    await proxy.aclose()


async def test_idle_wake_attributes_cold_to_resident_model(fake_launcher,
                                                           tmp_path,
                                                           http_client):
    """0.8.3: on a residency-reporting engine, a cold wake observed through
    a dispatched request is attributed to the wire model that got loaded,
    so the NEXT swap to this model is priced with its own evidence."""
    a = fake_launcher(decode_tps=100, cold_load_s=0.3, start_loaded=False)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "state": State.ONLINE_IDLE},
    ])
    states["a"].residency_known = True
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    await collect(res.stream)
    assert proxy.learner.get("a").cold_load_s > 0         # scalar (blended)
    assert proxy.learner.model_cold_s("a", MODEL) > 0     # per-model prior
    await proxy.aclose()


async def test_prober_residency_prices_second_model_cold(fake_launcher,
                                                         tmp_path,
                                                         http_client):
    """0.8.3 integration shape: the prober ingests the resident model from
    /health; a request for a DIFFERENT model is priced with the cold prior
    through the real router path. The engine still answers (the fake never
    swaps) - the charge is the routing truth, and the request must survive
    the wider TTFT window it buys."""
    a = fake_launcher(decode_tps=100, model="resident-x")
    st = mk_state("a", base_url=a.base_url + "/v1", models=[MODEL],
                  seed_decode_tps=100, seed_cold_load_s=75)
    st.state = State.ONLINE_LOADED
    states = {"a": st}
    prober = Prober(states, interval=0.1, timeout=0.9, strikes=2)
    prober.start()
    proxy = None
    try:
        deadline = time.time() + 5.0
        while not st.residency_known and time.time() < deadline:
            await asyncio.sleep(0.05)
        assert st.residency_known and st.loaded_model == "resident-x", \
            "prober never ingested residency from /health"
        cfg = Config(settings=Settings(), backends=[st.backend])
        learner = Learner(str(tmp_path / "stats.db"))
        router = Router(cfg, states, learner)
        br = router._backend_eta(st, mk_job("j1", model=MODEL, out=50))
        assert br.load_wait == pytest.approx(75.0)   # seed prior, no samples
        assert br.model_swap
        from wp.proxy import Proxy
        proxy = Proxy(cfg, states, router, learner, prober=prober)
        res = await proxy.chat(chat_body(stream=True), {})
        assert res.status_code == 200
        await collect(res.stream)
    finally:
        if proxy is not None:
            await proxy.aclose()
        await prober.stop()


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

    async def broken_finish(job, outcome=None):
        raise RuntimeError("bookkeeping exploded")
    monkeypatch.setattr(proxy.router, "finish", broken_finish)

    await res.stream.aclose()              # client walks away; must not raise
    assert states["a"].active == [], "slot leaked: teardown lost the release"
    await proxy.aclose()


# ---------- decision-row verdicts (cancel vs complete) ----------

async def test_client_cancel_midstream_marks_decision_cancelled(fake_launcher,
                                                                tmp_path):
    """The dashboard must not read a client abandon as a prediction miss:
    gen() records the verdict, the decision row is marked "cancelled" (the
    ETA stays as made) and the slot release is unchanged."""
    a = fake_launcher(decode_tps=20)       # slow stream: still running when we bail
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 20},
    ])
    res = await proxy.chat(chat_body(stream=True, max_tokens=64), {})
    assert res.status_code == 200
    await res.stream.__anext__()           # first token relayed: slot is held
    assert proxy.router.decisions[-1].get("actual_s") is None, \
        "running streams must not be stamped yet"
    await res.stream.aclose()              # client walks away
    d = proxy.router.decisions[-1]
    assert d["outcome"] == "cancelled"
    assert d["actual_s"] is not None
    assert d["ttft_s"] is not None
    assert states["a"].active == [], "slot must be freed by the cancelled teardown"
    await proxy.aclose()


async def test_completed_stream_decision_carries_no_verdict(fake_launcher,
                                                            tmp_path):
    """The guard on the marking: a stream that runs to completion keeps the
    plain 'actual' rendering - no outcome field on the row (lean log)."""
    a = fake_launcher(decode_tps=200)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 200},
    ])
    res = await proxy.chat(chat_body(stream=True), {})
    body = await collect(res.stream)
    assert b"data:" in body
    d = proxy.router.decisions[-1]
    assert "outcome" not in d, "completed streams must not carry a verdict marker"
    assert d["actual_s"] is not None
    await proxy.aclose()


async def test_upstream_error_after_output_marks_decision(fake_launcher, tmp_path,
                                                          http_client):
    """An engine that drops the connection mid-stream is an ERROR verdict,
    not a cancel: the row is marked upstream_error (the log line still
    fires, teardown unchanged). cut_connection makes the fake drop the TCP
    connection - mid_stream_fail_after alone ends the stream CLEANLY (short
    EOF), which is not an error the proxy can see."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, mid_stream_fail_after=5, cut_connection=True)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    body = await collect(res.stream)      # gen() swallows the cut: short body
    assert b"data:" in body
    d = proxy.router.decisions[-1]
    assert d["outcome"] == "upstream_error"
    assert d["actual_s"] is not None
    assert states["a"].active == []
    await proxy.aclose()


async def test_preoutput_client_cancel_stamps_decision_cancelled(fake_launcher,
                                                                 tmp_path,
                                                                 http_client):
    """Client disconnect during prefill (before gen() ever runs): the dispatch
    already recorded a decision row - the cancel path must stamp it cancelled
    instead of leaving '~running' on the dashboard forever, and free the
    slot."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, stall=True)   # accepted, never answers: pre-output wait
    task = asyncio.create_task(proxy.chat(chat_body(stream=True), {}))
    await asyncio.sleep(0.3)                 # let it dispatch and enter the wait
    assert proxy.router.decisions, "request must be dispatched before the cancel"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    d = proxy.router.decisions[-1]
    assert d["outcome"] == "cancelled"
    assert d["actual_s"] is not None
    assert states["a"].active == [], "cancel path must free the slot"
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


# ---------- reasoning-aware streaming (investigation 2026-12-22 §2.1/§2.2) ----------

def test_sse_reasoning_detection():
    """Reasoning deltas (reasoning_content / reasoning) are generation but NOT
    visible content; heartbeats, empty deltas and junk are neither."""
    r_line = 'data: {"choices":[{"index":0,"delta":{"reasoning_content":"hmm"}}]}'
    r2 = 'data: {"choices":[{"index":0,"delta":{"reasoning":"hmm"}}]}'
    c_line = 'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}'
    assert _sse_chunk_reasoning(r_line) and _sse_chunk_reasoning(r2)
    assert not _sse_chunk_reasoning(c_line)
    assert _sse_chunk_content(c_line)
    assert not _sse_chunk_content(r_line), "reasoning is not visible content"
    # empty/absent reasoning strings are not generation
    assert not _sse_chunk_reasoning(
        'data: {"choices":[{"index":0,"delta":{"reasoning_content":""}}]}')
    assert not _sse_chunk_reasoning('data: {"choices":[{"index":0,"delta":{}}]}')
    # legacy OpenAI shape: function_call deltas are visible output
    fc = ('data: {"choices":[{"index":0,"delta":{"function_call":'
          '{"name":"get_weather","arguments":"{}"}}}]}')
    assert _sse_chunk_content(fc)
    assert not _sse_chunk_reasoning(fc)
    # junk tolerated everywhere (non-dict choices, non-str reasoning, ...)
    for junk in (": ping", "", "data: [DONE]", "data: not json",
                 'data: {"choices": ["x"]}',
                 'data: {"choices":[{"delta":{"reasoning_content":5}}]}',
                 'data: ["list"]',
                 'data: {"choices":[{"delta":{"function_call":{}}}]}'
                 'data: {"choices":[{"delta":{"unknown_field":"x"}}]}'):
        assert not _sse_chunk_reasoning(junk)
        assert not _sse_chunk_content(junk)


def test_sse_chunk_finished_junk():
    """The watchdog's finish check runs on EVERY line until the first
    generated delta arrives: a malformed choices shape from a buggy engine
    must not crash the request (it is checked before content/reasoning
    guards get a chance). Junk -> not finished; real finish -> finished."""
    assert not _sse_chunk_finished('data: {"choices": ["x"]}')
    assert not _sse_chunk_finished(
        'data: {"choices": {"0": {"finish_reason": "stop"}}}')
    assert not _sse_chunk_finished('data: {"choices": [{"delta": {}}]}')
    assert not _sse_chunk_finished('data: {"choices": [null]}')
    assert _sse_chunk_finished('data: {"choices": [{"finish_reason": "stop"}]}')
    assert _sse_chunk_finished('data: {"choices": [{"finish_reason": "length"}]}')


def test_generated_token_counts_defensive():
    """Usage metadata wins when reliable; chunk counts are the fallback;
    junk usage shapes must never corrupt the numbers."""
    # no usage: chunk counts per kind, reasoning in the total
    assert _generated_token_counts(None, 30, 12) == (42, 30, None)
    # usage total + reasoning split wins exactly
    u = {"completion_tokens": 100, "prompt_tokens": 55,
         "completion_tokens_details": {"reasoning_tokens": 40}}
    assert _generated_token_counts(u, 30, 12) == (100, 60, 55)
    # usage total without a split: the chunk-count share scales the total
    total, vis, prompt = _generated_token_counts({"completion_tokens": 50}, 10, 10)
    assert (total, vis, prompt) == (50, 25, None)
    # junk usage falls back to the counts
    assert _generated_token_counts({"completion_tokens": "lots",
                                    "prompt_tokens": None,
                                    "completion_tokens_details": "nope"},
                                   5, 5) == (10, 5, None)
    # negative numbers are junk, not measurements
    assert _generated_token_counts({"completion_tokens": -3}, 5, 5) == (10, 5, None)
    assert not _generated_token_counts(None, 0, 0)[0]


def test_ttft_deadline_scales_grace_with_window():
    """0.4.1 fix 1: the watchdog grace is proportional to the predicted
    window (TTFT_SLACK_FRACTION), floored at OVERRUN_GRACE_S. A fixed grace
    is generous for a 2 s prediction and fatal for a 30 s one - prediction
    error grows with the window itself (live 0.4.0: healthy ~500 tok/s
    prefills killed at a 28.4 s deadline because the learned rate ran 3x
    hot)."""
    # small window: the floor dominates -> identical to the old behaviour
    h = InFlightHandle(rid="r1", dispatched_at=100.0, eta_total_s=10.0,
                       first_token_expected_at=102.0)
    assert _ttft_deadline(h, 100.0) == pytest.approx(105.0)   # 102 + 3.0 floor
    # window past the crossover (10 s at 30%): proportional slack takes over
    h = InFlightHandle(rid="r2", dispatched_at=100.0, eta_total_s=40.0,
                       first_token_expected_at=130.0)
    assert _ttft_deadline(h, 100.0) == pytest.approx(139.0)   # 130 + 0.30 * 30
    # no prediction on the handle: DEFAULT_TTFT_S window, same rule
    h = InFlightHandle(rid="r3", dispatched_at=100.0, eta_total_s=40.0)
    assert _ttft_deadline(h, 100.0) == pytest.approx(100.0 + 30.0 + 0.30 * 30.0)


def test_cached_prompt_tokens_parses_strata_shape():
    """usage.prompt_tokens_details.cached_tokens (verified on Strata 0.1.79:
    0 on a cold prompt, 31-of-35 on an identical repeat). Junk shapes yield
    None - the learner then falls back to its plausibility cap instead of
    guessing."""
    assert _cached_prompt_tokens(
        {"prompt_tokens_details": {"cached_tokens": 31}}) == 31
    assert _cached_prompt_tokens(
        {"prompt_tokens_details": {"cached_tokens": 0}}) == 0
    assert _cached_prompt_tokens(
        {"prompt_tokens_details": {"cached_tokens": "lots"}}) is None
    assert _cached_prompt_tokens({"prompt_tokens_details": "nope"}) is None
    assert _cached_prompt_tokens({"prompt_tokens_details": {}}) is None
    assert _cached_prompt_tokens({}) is None
    assert _cached_prompt_tokens(None) is None
    assert _cached_prompt_tokens("junk") is None
    assert _cached_prompt_tokens(
        {"prompt_tokens_details": {"cached_tokens": -3}}) is None


async def test_reasoning_stream_no_false_failover(fake_launcher, tmp_path,
                                                  monkeypatch, http_client):
    """REGRESSION (§2.1 original bug): a thinking model emitting reasoning
    deltas before any content used to look like a stall - the pre-output
    watchdog failed the request over mid-reasoning. Reasoning deltas are
    backend progress: the request must stay on its backend and the stream
    must relay them untouched."""
    monkeypatch.setattr("wp.proxy.OVERRUN_GRACE_S", 0.2)
    a = fake_launcher(decode_tps=100)
    b = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
        {"id": "b", "handle": b, "seed_decode_tps": 100},
    ])
    # 10 reasoning deltas at 20 tok/s = 0.5 s of thinking > 0.2 s grace:
    # the old content-only watchdog overran HERE and failed the request over
    await a.lever(http_client, reasoning_tokens=10, reasoning_tps=20)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    assert res.backend_id == "a", "reasoning phase must not trigger failover"
    assert b.engine.requests_started == 0, "healthy backend was failed over from"
    body = await collect(res.stream)
    text = body.decode()
    assert "reasoning_content" in text, "reasoning deltas must be relayed as-is"
    assert "lorem" in text and '"finish_reason": "stop"' in text
    assert states["a"].active == [], "slot must be freed after the stream"
    await proxy.aclose()


async def test_reasoning_heavy_learning_not_polluted(fake_launcher, tmp_path,
                                                     http_client):
    """REGRESSION (§2.2): reasoning time used to be charged to prefill and
    reasoning tokens were excluded from the decode count. A thinking-heavy
    request must learn: the prefill window ends at the first GENERATED delta,
    the decode rate counts ALL generated tokens, the visible mean stays
    visible-scale while the ETA mean tracks the total."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "seed_prefill_tps": 0},
    ])
    await a.lever(http_client, reasoning_tokens=40, reasoning_tps=100)
    # long prompt so the prefill window dominates the timing overhead
    body = chat_body(stream=True,
                     messages=[{"role": "user", "content": "remember me " * 200}])
    res = await proxy.chat(body, {})
    assert res.status_code == 200
    await collect(res.stream)
    learned = proxy.learner.get("a")
    # THE regression core: 600 prompt tokens over the ~0.3 s prefill (window
    # ends at the first REASONING delta): ~1800 tok/s. The old code charged
    # the whole thinking phase to prefill too: 600/(0.3+1.0) ~= 460 - far
    # below. Prefill timing is one big sleep, so this rate is stable.
    assert learned.prefill_tps > 1200.0, learned.prefill_tps
    # decode window now spans reasoning + content. The fake engine's chunk
    # sleeps quantise to the OS timer tick (~15 ms), so the raw observed
    # rate is machine noise: the seed (alpha 0.2) anchors the estimate.
    assert learned.decode_tps == pytest.approx(100.0, rel=0.25), learned.decode_tps
    # visible vs total - exact, timing-independent: 40 reasoning + 65
    # content chunks (the fake emits one chunk per word of its lorem text).
    # Old code: gen mean 65 (reasoning invisible), prefill polluted.
    assert learned.out_tokens_mean == pytest.approx(65)
    assert learned.gen_tokens_mean == pytest.approx(105)
    assert learned.total_tokens_out == 105
    await proxy.aclose()


async def test_reasoning_exhausted_budget_learns_decode(fake_launcher, tmp_path,
                                                        http_client):
    """The live pollution pattern: thinking exhausts max_tokens - the stream
    is ALL reasoning, content empty, finish=length. Old code counted zero
    tokens (no decode sample ever; the thinking time was charged to
    prefill). Reasoning tokens ARE generated tokens."""
    a = fake_launcher(decode_tps=50)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 50, "seed_prefill_tps": 0},
    ])
    await a.lever(http_client, reasoning_tokens=20, reasoning_tps=50,
                  exhausted_by_reasoning=True)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200, "reasoning-only stream must not fail over"
    assert res.backend_id == "a"
    body = await collect(res.stream)
    text = body.decode()
    assert "reasoning_content" in text
    assert '"finish_reason": "length"' in text
    assert "lorem" not in text
    learned = proxy.learner.get("a")
    # 20 reasoning tokens over the generation window: the seed anchors the
    # estimate against OS timer-tick noise in the fake's per-chunk sleeps
    assert learned.decode_tps == pytest.approx(50.0, rel=0.2), learned.decode_tps
    # 20 < MIN_LENGTH_SAMPLE_TOKENS: probe-sized, so it teaches no LENGTH -
    # decode speed above still learned. The budget-exhaustion fix is about
    # decode accounting, and that must not depend on the length floor.
    assert learned.gen_tokens_mean == 0.0
    assert learned.out_tokens_mean == 0.0, "no visible output was produced"
    await proxy.aclose()


async def test_stream_usage_metadata_drives_learning(fake_launcher, tmp_path,
                                                     http_client):
    """Engine-reported usage in-stream wins over the chunk heuristic: the
    total, the reasoning split and the prompt count all come from usage."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "seed_prefill_tps": 0},
    ])
    await a.lever(http_client, reasoning_tokens=10, usage_in_stream=True)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    body = await collect(res.stream)
    assert b'"usage"' in body, "usage chunk must be relayed untouched"
    learned = proxy.learner.get("a")
    # usage WINS over the chunk heuristic: completion 42 (32 content +
    # 10 reasoning per the engine's own counts), split exact
    assert learned.gen_tokens_mean == pytest.approx(42)
    assert learned.out_tokens_mean == pytest.approx(32)
    # seed anchors the rate against OS timer-tick noise in the fake's sleeps
    assert learned.decode_tps == pytest.approx(100.0, rel=0.25), learned.decode_tps
    await proxy.aclose()


async def test_cached_repeat_excluded_from_prefill_learning(fake_launcher,
                                                            tmp_path,
                                                            http_client,
                                                            monkeypatch):
    """0.4.1 fix 2 (wire path): the engine reports its prompt-cache hit in
    usage.prompt_tokens_details.cached_tokens (Strata 0.1.79 shape). The
    number must travel from the response body to the learner, where a
    cache-dominated sample is excluded from prefill_tps - it measured a
    cache lookup, not prompt processing."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_prefill_tps": 0},
    ])
    await a.lever(http_client, cached_tokens=3)   # "say hi please" = 3 tokens
    seen = {}
    orig = proxy.learner.record_request

    def spy(backend_id, **kw):
        seen.update(kw)
        return orig(backend_id, **kw)

    monkeypatch.setattr(proxy.learner, "record_request", spy)
    res = await proxy.chat(chat_body(), {})       # non-stream: usage in body
    assert res.status_code == 200
    assert seen.get("cached_tokens") == 3, "cached_tokens must reach the learner"
    # 3 of 3 prompt tokens cached: the sample taught nothing about speed
    assert proxy.learner.get("a").prefill_tps == 0.0
    # 0.5.0 workstream A: the same report lands as cache EVIDENCE (hit,
    # remainder 0/3) - prefill exclusion and evidence are one signal
    st = proxy.learner.get("a")
    assert st.n_cache_obs == 1 and st.n_cache_hits == 1
    assert st.cache_remainder == pytest.approx(0.0)
    await proxy.aclose()


async def test_stream_cache_evidence_updates_learner(fake_launcher, tmp_path,
                                                     http_client):
    """0.5.0 workstream A (wire path): the stream path feeds the evidence
    model too - the engine's in-stream usage report (usage_in_stream lever)
    travels through gen()'s completion accounting into the learner's cache
    fields, not just into the spy-level kwargs."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, cached_tokens=2, usage_in_stream=True)
    res = await proxy.chat(chat_body(stream=True), {})    # "say hi please"
    assert res.status_code == 200
    await collect(res.stream)
    st = proxy.learner.get("a")
    # 3 prompt tokens, 2 served from cache: one confirmed hit, remainder
    # 1/3 - first evidence sets the EWMA outright
    assert st.n_cache_obs == 1 and st.n_cache_hits == 1
    assert st.cache_remainder == pytest.approx(1 / 3)
    assert st.cache_obs_at > 0.0
    await proxy.aclose()


async def test_cancelled_stream_leaves_no_cache_evidence(fake_launcher,
                                                         tmp_path,
                                                         http_client):
    """0.5.0 workstream A: only COMPLETED requests carry evidence. A client
    abandon mid-stream (the engine may have been mid-reuse, the report never
    even arrived) must not teach the router anything - cancelled, failed and
    malformed traffic is structurally excluded from the evidence model."""
    a = fake_launcher(decode_tps=20)       # slow: still streaming when we bail
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 20},
    ])
    await a.lever(http_client, cached_tokens=3)
    res = await proxy.chat(chat_body(stream=True, max_tokens=64), {})
    assert res.status_code == 200
    await res.stream.__anext__()           # first token relayed
    await res.stream.aclose()              # client walks away
    d = proxy.router.decisions[-1]
    assert d["outcome"] == "cancelled", "test premise: the request was cancelled"
    st = proxy.learner.get("a")
    assert st.n_cache_obs == 0 and st.n_cache_hits == 0
    assert st.cache_obs_at == 0.0
    assert st.len_window == [], "a cancelled completion teaches no length"
    await proxy.aclose()


async def test_completed_requests_fill_the_length_window(fake_launcher,
                                                         tmp_path,
                                                         http_client):
    """0.5.0 workstream B (wire paths): completed stream AND non-stream
    requests both feed the robust length window with their TOTAL generated
    length (the gen/decode_tps scale) - the same completion accounting the
    EWMA means use, on both protocol paths."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    res = await proxy.chat(chat_body(), {})              # non-stream: 32 tok
    assert res.status_code == 200
    st = proxy.learner.get("a")
    assert st.len_window == [32.0]
    # in-stream usage: the engine's own completion count wins over the
    # chunk-count heuristic (one SSE chunk ~= one token - the fake's word
    # splitting would otherwise over-count)
    await a.lever(http_client, usage_in_stream=True)
    res = await proxy.chat(chat_body(stream=True, max_tokens=64), {})
    body = await collect(res.stream)
    assert b"data:" in body
    assert st.len_window == [32.0, 64.0]                 # stream path too
    # the EWMA means keep being fed in parallel (display + cold-start chain)
    assert st.gen_tokens_mean == pytest.approx(0.8 * 32.0 + 0.2 * 64.0)
    await proxy.aclose()


async def test_eta_prices_robust_length_not_contaminated_ewma(fake_launcher,
                                                              tmp_path):
    """0.5.0 workstream B (end to end): the live overpricing driver - an
    EWMA gen mean dragged up by 2,300-token outliers (learned ~1600) while
    the workload's real median is ~770. The ETA must price the robust
    window estimate (~674 tok after thin-window shrinkage), not the
    contaminated EWMA: ~6.7 s of decode at 100 tok/s, not ~16 s."""
    # the fake runs fast (500 tok/s) so the test stays quick; the LEARNED
    # decode rate below is 100 tok/s - that is what the ETA prices with
    a = fake_launcher(decode_tps=500)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100,
         "seed_prefill_tps": 2000},
    ])
    l = proxy.learner
    for i in range(20):
        out = 750 + (i % 5) * 10
        l.record_request("a", prompt_tokens=400, output_tokens=out,
                         prefill_s=0.2, decode_s=out / 100.0)
    for out in (2300, 2450, 2600):
        l.record_request("a", prompt_tokens=400, output_tokens=out,
                         prefill_s=0.2, decode_s=out / 100.0)
    assert l.get("a").gen_tokens_mean > 1200, "test premise: EWMA contaminated"
    # a generous cap: the client cap must NOT be what bounds the estimate
    res = await proxy.chat(chat_body(max_tokens=2048), {})
    assert res.status_code == 200
    d = proxy.router.decisions[-1]
    # robust estimate ~674 tok at 100 tok/s -> ~6.7 s + a whisker of
    # prefill; the contaminated EWMA would price ~16 s, the configured
    # default only ~4 s
    assert 5.5 < d["eta_s"] < 9.0, d
    await proxy.aclose()


async def test_prompt_ratio_hint_travels_to_learner(fake_launcher, tmp_path,
                                                    http_client, monkeypatch):
    """Storm fix 3 (wire path): usage.prompt_tokens is the engine's real
    tokenizer count; the proxy's chars/4 estimate is not. The ratio
    (reported / estimate) must travel from the response body to the learner
    - gated on a sizeable estimate, because a 3-token estimate is noise,
    not a tokenizer signal."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a},
    ])
    await a.lever(http_client, prompt_report_factor=2.0)
    seen = []
    orig = proxy.learner.record_request

    def spy(backend_id, **kw):
        seen.append(kw)
        return orig(backend_id, **kw)

    monkeypatch.setattr(proxy.learner, "record_request", spy)
    # tiny prompt: estimate 3 tokens < MIN_RATIO_SAMPLE_TOKENS -> withheld
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 200
    assert seen[-1].get("prompt_ratio") is None
    assert proxy.learner.get("a").token_ratio == 1.0
    # sizeable prompt: the engine reports 2x the chars/4 estimate and the
    # ratio hint must arrive (first observation sets the ratio outright)
    big = chat_body(messages=[{"role": "user", "content": "remember me " * 200}])
    res = await proxy.chat(big, {})
    assert res.status_code == 200
    assert seen[-1].get("prompt_ratio") == pytest.approx(2.0)
    assert proxy.learner.get("a").token_ratio == pytest.approx(2.0)
    await proxy.aclose()


async def test_cancellation_mid_reasoning_releases_slot(fake_launcher, tmp_path,
                                                        http_client):
    """Client disconnect during the reasoning phase: cancel upstream, free
    the slot - same contract as mid-content, no leaks."""
    a = fake_launcher(decode_tps=20)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 20},
    ])
    await a.lever(http_client, reasoning_tokens=30, reasoning_tps=10)  # 3 s thinking
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    first = await res.stream.__anext__()
    assert b"reasoning_content" in first
    await res.stream.aclose()                 # client walks away mid-reasoning
    assert states["a"].active == [], "slot leaked after mid-reasoning disconnect"
    await proxy.aclose()


async def test_text_only_stream_accounting_unchanged(fake_launcher, tmp_path):
    """No reasoning anywhere: total == visible, decode rate and length means
    behave exactly as before the reasoning-awareness change."""
    a = fake_launcher(decode_tps=200)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 200},
    ])
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    await collect(res.stream)
    learned = proxy.learner.get("a")
    expected = len(("lorem ipsum " * 32).split(" "))
    assert learned.out_tokens_mean == pytest.approx(expected)
    assert learned.gen_tokens_mean == pytest.approx(expected)
    assert learned.decode_tps == pytest.approx(200.0, rel=0.2), learned.decode_tps
    await proxy.aclose()


async def test_eta_predicts_total_generated_len(fake_launcher, tmp_path,
                                                monkeypatch, http_client):
    """The ETA scale must be TOTAL generated: after a reasoning-heavy sample
    the next job's output_pred tracks the learned TOTAL length (reasoning
    included), not the visible-only mean - out_pred/decode_tps then prices
    the whole generation, thinking time included. 0.5.0 contract: one
    completion is thin evidence - the window median shrinks toward the
    configured default until the ring fills, then predicts the median
    outright."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 0, "seed_prefill_tps": 0},
    ])
    await a.lever(http_client, reasoning_tokens=40, reasoning_tps=100)
    res = await proxy.chat(chat_body(stream=True), {})
    await collect(res.stream)
    # 40 reasoning + 65 content chunks (fake lorem words), timing-free
    assert proxy.learner.get("a").gen_tokens_mean == pytest.approx(105)
    # fill the rest of the ring with the same completion (the wire
    # accounting above is verified; record_request keeps the test fast)
    for _ in range(LEN_WINDOW_N - 1):
        proxy.learner.record_request("a", prompt_tokens=100,
                                     output_tokens=105, prefill_s=0.05,
                                     decode_s=1.05, visible_tokens=65)
    # second request (no max_tokens cap): capture the job the router sees
    seen = {}
    orig_submit = proxy.router.submit

    async def spy(job):
        seen["out_pred"] = job.output_pred
        return await orig_submit(job)

    monkeypatch.setattr(proxy.router, "submit", spy)
    body2 = chat_body(stream=True)
    del body2["max_tokens"]
    res2 = await proxy.chat(body2, {})
    assert res2.status_code == 200
    await collect(res2.stream)
    # full ring -> pure median: 105 total (the visible-only scale would
    # predict 65)
    assert seen["out_pred"] == pytest.approx(105.0, rel=0.05), seen["out_pred"]
    await proxy.aclose()


# ---------- protocol-level format coverage (2026-12-22 model-agnostic
# audit): the fixtures below exercise wire-format conventions of different
# engine families through the same normaliser - none of them requires real
# model hardware. The Qwen4/Strata-shaped regression tests above stay: they
# reproduce the original production issue. ----------

async def test_reasoning_field_variant_end_to_end(fake_launcher, tmp_path,
                                                  http_client):
    """Gateways that follow vLLM's documented delta field name the reasoning
    delta `reasoning` instead of `reasoning_content`. The normaliser knows
    both conventions; whichever the engine sent is relayed untouched."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, reasoning_tokens=8, reasoning_field="reasoning")
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    text = (await collect(res.stream)).decode()
    assert '"reasoning": "think0 "' in text, "engine's field name relayed as-is"
    assert "reasoning_content" not in text
    learned = proxy.learner.get("a")
    # 8 reasoning + 65 content chunks (fake lorem words), exact and timing-free
    assert learned.gen_tokens_mean == pytest.approx(73)
    assert learned.out_tokens_mean == pytest.approx(65)
    await proxy.aclose()


async def test_interleaved_reasoning_and_content(fake_launcher, tmp_path,
                                                 http_client):
    """Engines that alternate reasoning and visible deltas mid-stream (not
    just think-then-answer): every chunk is progress, both kinds count on
    their own scale, all of it relays in order."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, reasoning_tokens=5, reasoning_interleave=True)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    text = (await collect(res.stream)).decode()
    assert text.count('"reasoning_content"') == 5, "one delta per interleaved chunk"
    learned = proxy.learner.get("a")
    # 5 reasoning + 65 content chunks
    assert learned.gen_tokens_mean == pytest.approx(70)
    assert learned.out_tokens_mean == pytest.approx(65)
    await proxy.aclose()


async def test_tool_call_stream_relayed_and_counted(fake_launcher, tmp_path):
    """Streaming tool calls are VISIBLE output: they set TTFT, count on the
    visible scale and relay untouched - unchanged by reasoning-awareness."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "tools": True},
    ])
    tools = [{"type": "function",
              "function": {"name": "get_weather",
                           "parameters": {"type": "object"}}}]
    body = chat_body(stream=True, tools=tools,
                     messages=[{"role": "user", "content": "weather? %%TOOL%%"}])
    res = await proxy.chat(body, {})
    assert res.status_code == 200
    assert res.backend_id == "a"
    text = (await collect(res.stream)).decode()
    assert '"tool_calls"' in text
    assert '"finish_reason": "tool_calls"' in text
    learned = proxy.learner.get("a")
    # fake emits 2 tool deltas (name chunk + args chunk); no reasoning.
    # 2 < MIN_LENGTH_SAMPLE_TOKENS: probe-sized completions teach no length
    # (0.4.1 de-contamination) - the relay/finish semantics above are what
    # this test anchors, the length means stay untouched.
    assert learned.out_tokens_mean == 0.0
    assert learned.gen_tokens_mean == 0.0
    await proxy.aclose()


async def test_reasoning_then_tool_call_stream(fake_launcher, tmp_path,
                                               monkeypatch, http_client):
    """A thinking model calling a tool: reasoning deltas first (0.3 s of
    thinking - longer than the watchdog grace), then tool-call deltas.
    Reasoning must not trigger failover; tool calls are visible output."""
    monkeypatch.setattr("wp.proxy.OVERRUN_GRACE_S", 0.2)
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "tools": True},
    ])
    await a.lever(http_client, reasoning_tokens=6, reasoning_tps=20)
    tools = [{"type": "function",
              "function": {"name": "get_weather",
                           "parameters": {"type": "object"}}}]
    body = chat_body(stream=True, tools=tools,
                     messages=[{"role": "user", "content": "%%TOOL%%"}])
    res = await proxy.chat(body, {})
    assert res.status_code == 200
    assert res.backend_id == "a", "reasoning phase must not trigger failover"
    text = (await collect(res.stream)).decode()
    assert "reasoning_content" in text
    assert '"finish_reason": "tool_calls"' in text
    learned = proxy.learner.get("a")
    # 6 reasoning deltas + 2 tool deltas (name + args) = 8 total: still
    # below MIN_LENGTH_SAMPLE_TOKENS, so no length is taught - the anchors
    # here are the no-failover and relay semantics above.
    assert learned.gen_tokens_mean == 0.0
    assert learned.out_tokens_mean == 0.0
    await proxy.aclose()


# ---------- tool-call stream validity + malformed SSE (compatibility
# matrix, Phase 2/4): the client-visible stream must stay VALID, not merely
# avoid the watchdog. Reconstruction below mimics what an OpenAI SDK client
# does with the deltas. ----------

def _iter_sse(text: str):
    """Yield (payload|None, raw_line) for every data: line; None payload =
    not parseable JSON (junk the engine emitted)."""
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln.startswith("data:"):
            continue
        payload = ln[5:].strip()
        if not payload or payload == "[DONE]":
            yield None, ln
            continue
        try:
            yield json.loads(payload), ln
        except ValueError:
            yield None, ln


async def test_torn_parallel_tool_calls_relay_valid(fake_launcher, tmp_path,
                                                    http_client):
    """Phase 4: function names and arguments torn across SSE chunks and TWO
    parallel tool calls with distinct indexes/ids. Waypoint must relay every
    fragment in order - the client reconstructs the calls exactly - and the
    fragments must count as visible output, never as reasoning."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100, "tools": True},
    ])
    await a.lever(http_client, tool_tearing=True, done_marker=True)
    tools = [{"type": "function",
              "function": {"name": n, "parameters": {"type": "object"}}}
             for n in ("get_weather", "get_time")]
    body = chat_body(stream=True, tools=tools,
                     messages=[{"role": "user", "content": "%%TOOLS2%%"}])
    res = await proxy.chat(body, {})
    assert res.status_code == 200
    text = (await collect(res.stream)).decode()
    assert text.rstrip().endswith("data: [DONE]")
    # client-side reconstruction (OpenAI SDK style)
    names, args, ids, indexes = {}, {}, {}, set()
    finish = None
    for payload, _ln in _iter_sse(text):
        if payload is None:
            continue
        for ch in payload.get("choices") or []:
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                i = tc.get("index", 0)
                indexes.add(i)
                fn = tc.get("function") or {}
                if fn.get("name"):
                    names[i] = names.get(i, "") + fn["name"]
                if "arguments" in fn:
                    args[i] = args.get(i, "") + fn["arguments"]
                if tc.get("id"):
                    ids[i] = tc["id"]
    assert finish == "tool_calls"
    assert names == {0: "get_weather", 1: "get_time"}, names
    assert args == {0: '{"city": "London"}', 1: '{"tz": "UTC"}'}, args
    assert indexes == {0, 1}
    assert len(ids) == 2 and all(ids.values()), "each call needs its own id"
    assert ids[0] != ids[1]
    # every torn fragment counted as visible output:
    # call 0 (get_weather, 18-char args): 1 head + 2 name frags + 5 arg
    #   frags = 8; call 1 (get_time, 13-char args): 1 + 2 + 4 = 7 -> 15.
    # 15 < MIN_LENGTH_SAMPLE_TOKENS: below the length floor, so the means
    # stay at 0 - the counting contract this test anchors is the RELAY
    # above (and totals: st.total_tokens_out).
    learned = proxy.learner.get("a")
    assert learned.out_tokens_mean == 0.0
    assert learned.gen_tokens_mean == 0.0
    assert learned.total_tokens_out == 15
    await proxy.aclose()


async def test_legacy_function_call_stream(fake_launcher, tmp_path, http_client):
    """Old-shape engines emit delta.function_call fragments with finish
    reason "function_call" (no tool_calls anywhere). Regression anchor for
    commit 1d2985d: before legacy function_call counted as visible output,
    such a stream looked stalled to the watchdog. The relay must stay
    byte-faithful and the fragments must count."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, legacy_function_call=True, done_marker=True)
    res = await proxy.chat(
        chat_body(stream=True,
                  messages=[{"role": "user", "content": "weather? %%TOOL%%"}]),
        {})
    assert res.status_code == 200
    assert res.backend_id == "a", "legacy tool call must not fail over"
    text = (await collect(res.stream)).decode()
    assert '"function_call"' in text
    assert '"finish_reason": "function_call"' in text
    assert '"tool_calls"' not in text
    # 1 name chunk + 3 argument fragments = 4 visible chunks; below the
    # length floor (MIN_LENGTH_SAMPLE_TOKENS) so the means stay untouched -
    # the anchor here is the relay fidelity + "must not fail over" above.
    learned = proxy.learner.get("a")
    assert learned.out_tokens_mean == 0.0
    assert learned.gen_tokens_mean == 0.0
    assert learned.total_tokens_out == 4
    await proxy.aclose()


async def test_junk_lines_and_done_marker_relayed_safely(fake_launcher, tmp_path,
                                                         http_client):
    """Malformed/incomplete SSE frames from a buggy engine (broken JSON,
    unknown shapes, null-content deltas, a truncated frame before the
    terminator): relayed or ignored safely, never crash the pipeline, never
    counted as tokens, and the [DONE] marker passes through."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, junk_lines=True, done_marker=True)
    res = await proxy.chat(chat_body(stream=True), {})
    assert res.status_code == 200
    assert res.backend_id == "a"
    text = (await collect(res.stream)).decode()
    assert "data: {not json" in text, "junk must be relayed untouched"
    assert '{"truncated": true' in text
    assert text.rstrip().endswith("data: [DONE]")
    # junk frames changed nothing about the accounting
    learned = proxy.learner.get("a")
    expected = len(("lorem ipsum " * 32).split(" "))
    assert learned.out_tokens_mean == pytest.approx(expected)
    assert learned.gen_tokens_mean == pytest.approx(expected)
    assert states["a"].active == []
    await proxy.aclose()


# ---------- non-stream usage accounting ----------

async def test_nonstream_without_usage_keeps_token_accounting(fake_launcher,
                                                              tmp_path,
                                                              http_client):
    """Accounting audit (compatibility matrix, Phase 3): engines that omit
    `usage` on non-stream responses. Before the fix, completion was unknown
    -> zero output tokens recorded AND the whole wall time charged to
    prefill (decode window collapsed to the 1 ms floor), poisoning
    prefill_tps. The response text must be estimated (chars/4, the same
    heuristic used for prompts) so totals and the time split stay sane."""
    a = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100,
         "seed_prefill_tps": 1000},
    ])
    await a.lever(http_client, no_usage_nonstream=True)
    res = await proxy.chat(chat_body(), {})     # non-stream, 32 fake tokens
    assert res.status_code == 200
    learned = proxy.learner.get("a")
    assert learned.total_tokens_out > 0, "output tokens lost without usage"
    assert learned.gen_tokens_mean > 0
    assert learned.out_tokens_mean > 0
    # decode window must not have collapsed: a measured decode rate exists
    assert learned.decode_tps > 0
    await proxy.aclose()


async def test_infinite_usage_is_junk_not_a_crash(fake_launcher, tmp_path,
                                                  http_client):
    """Hunter finding D end-to-end: an engine reporting usage.completion_tokens
    as Infinity (the bare JSON literal Python's json.dumps writes) used to
    raise OverflowError outside every guard - the non-stream path died before
    router.finish, so the client got a bare 500 AND the in-flight slot leaked
    (the box looked full; follow-on requests 502'd after the full queue
    wait). The usage must be treated as junk: estimate from the text like
    the no-usage path, keep the slot, keep serving."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ], queue_max_wait_s=2.0)
    await a.lever(http_client, infinite_usage=True)
    # self-verification: the wire really carries the non-finite literal
    raw = await http_client.post(a.base_url + "/v1/chat/completions",
                                 json=chat_body())
    assert b"Infinity" in raw.content
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 200, "Infinity usage turned a served completion into a 500"
    assert states["a"].active == [], "in-flight slot leaked"
    # the slot came back: the next request is served promptly, no queue
    # stall behind a zombie handle
    t0 = time.time()
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 200
    assert time.time() - t0 < 1.5, "second request stalled behind a leaked slot"
    # learning survived on the estimation fallback, for both requests
    assert proxy.learner.get("a").total_requests == 2
    await proxy.aclose()


def test_estimate_response_tokens_shapes():
    """Unit: the non-stream estimator reads message.content (visible),
    message.reasoning_content (generated-only), tool_calls / legacy
    function_call fragments (generated) - and tolerates junk shapes."""
    from wp.proxy import _estimate_response_tokens
    # plain text: 40 chars -> 10 tokens visible
    obj = {"choices": [{"message": {"role": "assistant",
                                    "content": "a" * 40}}]}
    assert _estimate_response_tokens(obj) == (10, 10)
    # reasoning adds to the total only: 20 chars -> 5 generated-only
    obj["choices"][0]["message"]["reasoning_content"] = "b" * 20
    assert _estimate_response_tokens(obj) == (15, 10)
    # Ollama/vLLM non-stream shape names the field `reasoning` instead
    # (docs.ollama.com openai-chat-completions; vLLM reasoning outputs).
    # The stream normaliser already accepts both names; the estimator
    # must not silently drop one.
    obj = {"choices": [{"message": {"role": "assistant",
                                    "content": "a" * 40,
                                    "reasoning": "b" * 20}}]}
    assert _estimate_response_tokens(obj) == (15, 10)
    # tool-call name + arguments count as generated
    obj = {"choices": [{"message": {
        "content": "",
        "tool_calls": [{"index": 0, "id": "c1", "type": "function",
                        "function": {"name": "get_weather",
                                     "arguments": '{"city": "London"}'}}]}}]}
    total, vis = _estimate_response_tokens(obj)
    assert vis == 0 and total == 11 // 4 + 18 // 4
    # legacy function_call shape
    obj = {"choices": [{"message": {
        "content": "", "function_call": {"name": "f", "arguments": "x" * 8}}}]}
    assert _estimate_response_tokens(obj) == (8 // 4, 0)
    # junk shapes never raise
    for junk in (None, [], {}, {"choices": "x"}, {"choices": [None]},
                 {"choices": [{"message": None}]},
                 {"choices": [{"message": {"content": None,
                                           "tool_calls": "x"}}]}):
        t, v = _estimate_response_tokens(junk)
        assert t >= 0 and v >= 0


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


async def test_sticky_session_prices_decode_on_sticky_box_length(fake_launcher,
                                                                 tmp_path):
    """0.6.6 end-to-end: one session, two requests. After the learner
    knows the sticky box runs 900-token generations and the other boxes
    256, the second request must be priced on 900 (the box that WILL
    generate the reply), not the fleet median 256."""
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": bid, "handle": fake_launcher(decode_tps=100),
         "seed_decode_tps": 100, "seed_prefill_tps": 100}
        for bid in ("a", "b", "c")
    ])
    hdr = {"x-waypoint-session": "chat-len"}
    r1 = await proxy.chat(chat_body(max_tokens=4096), hdr)
    assert r1.status_code == 200
    sticky = r1.backend_id
    others = [s for s in ("a", "b", "c") if s != sticky]
    # teach the learner: the sticky box runs 900-token generations, the
    # other boxes 256 (full windows -> medians outright, no shrinkage)
    for _ in range(LEN_WINDOW_N):
        proxy.learner.record_request(sticky, prompt_tokens=100,
                                     output_tokens=900, prefill_s=1.0,
                                     decode_s=9.0)
        for oid in others:
            proxy.learner.record_request(oid, prompt_tokens=100,
                                         output_tokens=256, prefill_s=1.0,
                                         decode_s=2.56)
    # spy on dispatch to read the job's output_pred
    seen = {}
    orig_submit = proxy.router.submit

    async def spy(job):
        seen["out_pred"] = job.output_pred
        return await orig_submit(job)

    proxy.router.submit = spy
    try:
        r2 = await proxy.chat(chat_body(max_tokens=4096,
                                        messages=[{"role": "user",
                                                   "content": "again please"}]),
                              hdr)
        assert r2.status_code == 200
    finally:
        proxy.router.submit = orig_submit
        await proxy.aclose()
    assert sticky, "first request never resolved a backend"
    assert seen.get("out_pred") == 900.0, \
        f"sticky session not priced on its box's length: {seen}"


async def test_sticky_session_slow_prefill_is_not_killed(fake_launcher, tmp_path):
    """Regression (0.4.3 sticky stall, live-verified): a sticky session is
    routed to the box that last served it, and the router assumed a prompt
    cache hit there - but the engine's cache had moved on (eviction, a
    different prefix, or a killed partial prefill that never got cached).
    The real prefill then ran long, and the old post-cache window (85% of
    the prefill credited as "saved") killed it mid-flight. The retry landed
    on the OTHER box, whose own assumed-hit window failed the same way:
    the kill storm that 0.4.2 shipped. The window must face the FULL
    prefill: the request completes on the sticky box, no watchdog kill,
    exactly one engine request per chat call."""
    a = fake_launcher(decode_tps=1000, prefill_tps=200)
    b = fake_launcher(decode_tps=1000, prefill_tps=200)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 1000,
         "seed_prefill_tps": 200},
        {"id": "b", "handle": b, "seed_decode_tps": 1000,
         "seed_prefill_tps": 200},
    ])
    hdr = {"x-waypoint-session": "sticky-slow"}
    r1 = await proxy.chat(chat_body(stream=True), hdr)
    assert r1.status_code == 200
    await collect(r1.stream)
    sticky_box = r1.backend_id
    # 3200 chars = 800 tokens; at 200 tok/s the REAL prefill takes 4 s.
    # Old window: 0.15*4 + 3.0 grace = 3.6 s -> healthy kill at 3.6 s,
    # retry diverting to the other box (~8 s total, 3 engine requests).
    # New window: 4 + 3.0 = 7 s -> completes on the sticky box at ~4 s.
    big = chat_body(stream=True,
                    messages=[{"role": "user", "content": "x" * 3200}])
    t0 = time.time()
    r2 = await proxy.chat(big, hdr)
    elapsed = time.time() - t0
    await collect(r2.stream)
    assert r2.status_code == 200
    assert r2.backend_id == sticky_box, \
        f"sticky box killed for a false window (landed on {r2.backend_id})"
    assert elapsed < 7.0, f"took {elapsed:.1f}s (kill+retry would be ~8 s)"
    assert a.engine.requests_started + b.engine.requests_started == 2, \
        "a watchdog kill fired on a healthy prefill"
    await proxy.aclose()


async def test_session_store_sweeps_expired_entries(tmp_path):
    """Regression (audit F5): remember_session grew the stickiness dict by
    one entry per conversation forever - expired entries were ignored by
    sticky_backend but never dropped. Once the store grows, expired entries
    must be swept; live entries and TTL semantics are untouched."""
    states = {"a": mk_state("a")}
    proxy = mk_proxy(states, tmp_path)
    now = time.time()
    proxy.sessions["live"] = ("a", now)
    for i in range(300):
        proxy.sessions[f"dead-{i}"] = ("a", now - 2000)   # older than the 900 s TTL
    # expired-but-unswept entries were ALREADY ignored before the fix;
    # that behaviour must not change
    assert proxy.sticky_backend("dead-0") == ""
    proxy.remember_session("fresh", "a")                  # triggers the sweep
    assert "fresh" in proxy.sessions
    assert "live" in proxy.sessions
    assert not any(k.startswith("dead-") for k in proxy.sessions)
    assert proxy.sticky_backend("live") == "a"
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


async def test_alias_fast_skips_backend_whose_window_is_too_small(fake_launcher,
                                                                  tmp_path):
    """0.6.9: the alias path picks among backends the request FITS - the
    ETA router's window gate now covers fast/best too. 'a' is the fastest
    decoder but a 2000-token request cannot fit its 1000-token window."""
    a = fake_launcher(decode_tps=300)
    b = fake_launcher(decode_tps=35)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300, "max_context": 1000},
        {"id": "b", "handle": b, "seed_decode_tps": 35, "max_context": 131072},
    ], default_model=MODEL)
    big = chat_body(model="fast",
                    messages=[{"role": "user", "content": "x" * 8000}])
    res = await proxy.chat(big, {})
    assert res.status_code == 200
    assert res.backend_id == "b", "fast must not dump a request that cannot fit"
    res2 = await proxy.chat(chat_body(model="fast"), {})
    assert res2.backend_id == "a", "when it fits, the fastest still wins"
    await proxy.aclose()


async def test_503_when_no_window_fits_instead_of_queue_shed(fake_launcher,
                                                             tmp_path):
    """0.6.9: one small-window backend + a request that cannot fit it.
    Before, the auto path queued until the adaptive deadline and died as a
    429 shed (~120 s); the gate in capable_states now fails it fast like
    every other incapable request - on the auto path AND the aliases.
    0.7.2: the 503 also NAMES the blocker (per-backend reasons) and the
    decision row that makes it visible after the fact."""
    a = fake_launcher(decode_tps=300)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300, "max_context": 100},
    ], default_model=MODEL)
    big = chat_body(messages=[{"role": "user", "content": "x" * 8000}])
    res = await proxy.chat(big, {})
    assert res.status_code == 503
    assert res.note == "no-capable-backend"
    assert proxy.router.waiting == [], "an unfit request must not queue"
    msg = json.loads(res.body)["error"]["message"]
    assert "a: context too large" in msg, "the 503 must say WHO failed WHAT"
    assert "compact" in msg, "window is the only blocker: say how to fix it"
    fast = chat_body(model="fast",
                     messages=[{"role": "user", "content": "x" * 8000}])
    res2 = await proxy.chat(fast, {})
    assert res2.status_code == 503
    assert proxy.router.shed_counts.get("no-capable") == 2, \
        "each refusal gets its own decision row"
    rows = [d for d in proxy.router.decisions
            if d.get("shed_kind") == "no-capable"]
    assert len(rows) == 2 and rows[0]["backend"] is None
    await proxy.aclose()


async def test_cap_overflow_routes_instead_of_503(fake_launcher, tmp_path):
    """0.8.1 regression: the prompt fits the window but prompt +
    max_tokens does not. The engine truncates generation at the limit
    natively (finish_reason=length), so the request must route - the old
    gate 503'd this shape while a cap AT the window sailed through."""
    a = fake_launcher(decode_tps=300)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 300, "max_context": 100},
    ], default_model=MODEL)
    body = chat_body(messages=[{"role": "user", "content": "x" * 300}],
                     max_tokens=50)     # est 75 fits; 75 + 50 > 100
    res = await proxy.chat(body, {})
    assert res.status_code == 200
    assert res.backend_id == "a"
    await proxy.aclose()


def test_offline_fits_excludes_avoid_and_disabled(fake_launcher, tmp_path):
    """offline_fits counts REBOOTS, not config or failover history: a
    disabled backend (owner's choice) and an avoided one (the router would
    never dispatch to it again) are not waited behind."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a},
    ])
    states["a"].state = State.OFFLINE
    job = mk_job("j", model=MODEL)
    assert [st.id for st in proxy.offline_fits(job)] == ["a"]
    job.avoid.add("a")
    assert proxy.offline_fits(job) == []
    job.avoid.discard("a")
    states["a"].backend.enabled = False
    assert proxy.offline_fits(job) == []


async def test_offline_fit_queues_rides_and_dispatches_on_return(fake_launcher,
                                                                 tmp_path):
    """0.7.2 storm fix: the only fitting backend is OFFLINE (a reboot in
    progress) - the request must QUEUE behind it and dispatch the moment
    it returns, not 503 until the client says "continue" by hand."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    states["a"].state = State.OFFLINE
    task = asyncio.create_task(proxy.chat(chat_body(), {}))
    while not proxy.router.waiting:
        await asyncio.sleep(0.01)
    assert not task.done(), "an offline fit must wait, not answer yet"
    states["a"].state = State.ONLINE_LOADED
    await proxy.router.on_event("state_change")
    res = await asyncio.wait_for(task, timeout=10)
    assert res.status_code == 200
    assert res.backend_id == "a"
    await proxy.aclose()


async def test_offline_fit_sheds_429_when_deadline_passes(fake_launcher,
                                                          tmp_path):
    """A backend that stays offline PAST the queue deadline sheds like any
    other waiter: retryable 429 + Retry-After, deadline shed row."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ], queue_max_wait_s=0.2)
    states["a"].state = State.OFFLINE
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 429
    assert "Retry-After" in res.extra_headers
    assert proxy.router.shed_counts.get("deadline") == 1
    assert proxy.router.waiting == []
    await proxy.aclose()


async def test_no_capable_503_names_each_blocker(fake_launcher, tmp_path):
    """0.7.2: the no-capable 503 lists WHY per backend - a gate failure
    with its numbers, a disabled box as the config choice it is - and
    stays quiet on the compact hint when the window is not the only
    blocker."""
    a = fake_launcher(decode_tps=100)
    b = fake_launcher(decode_tps=100)
    proxy, _ = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "max_context": 100},
        {"id": "b", "handle": b, "enabled": False},
    ], default_model=MODEL)
    big = chat_body(messages=[{"role": "user", "content": "x" * 8000}])
    res = await proxy.chat(big, {})
    assert res.status_code == 503
    msg = json.loads(res.body)["error"]["message"]
    assert "a: context too large (est 2000 > window 100)" in msg
    assert "b: disabled" in msg
    assert "compact" not in msg, \
        "a disabled box is not fixable by compacting: no hint"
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

# ---------- upstream status honesty (full-codebase audit F6) ----------

async def test_redirect_response_is_relayed_not_rewritten(fake_launcher, tmp_path,
                                                          http_client):
    """Regression (audit F6): a 3xx from upstream (base_url typo pointing at
    a redirecting endpoint) slipped past both error guards and returned the
    redirect page as a 200 completion - silent success. The status must be
    relayed untouched, the slot released, and no learning recorded."""
    a = fake_launcher(decode_tps=100)
    proxy, states = build(fake_launcher, tmp_path, [
        {"id": "a", "handle": a, "seed_decode_tps": 100},
    ])
    await a.lever(http_client, redirect_status=302)
    res = await proxy.chat(chat_body(), {})
    assert res.status_code == 302, f"redirect rewritten to {res.status_code}"
    assert b"Moved" in (res.body or b"")
    assert states["a"].active == [], "redirect leaked an InFlightHandle"
    assert proxy.learner.get("a").n_samples == 0
    await proxy.aclose()

# ---------- independent final-review fixes ----------

class _CannedTransport(httpx.AsyncBaseTransport):
    """Replays canned bytes (or an async iterator of chunks) for every
    request, so wire-level behaviour can be tested without a live engine."""

    def __init__(self, content):
        self.content = content

    async def handle_async_request(self, request):
        return httpx.Response(200, headers={"content-type": "application/json"},
                              content=self.content)


async def test_keepalive_storm_trips_ttft_watchdog(tmp_path):
    """Regression (final review N1): a backend sending ONLY SSE keep-alives
    kept phase 1's wait_for fed with fast lines, so the predicted-TTFT
    deadline was never checked (each __anext__ returned well inside its
    timeout) and `pending` grew without bound. The watchdog must trip on
    the deadline itself: prompt safe-failover verdict, not an 8s+ hang."""
    st = mk_state("a", models=[MODEL])
    st.state = State.ONLINE_LOADED
    states = {"a": st}
    proxy = mk_proxy(states, tmp_path)
    old = proxy.client

    async def heartbeats():
        while True:
            yield b": keep-alive\n\n"
            await asyncio.sleep(0.01)

    proxy.client = httpx.AsyncClient(transport=_CannedTransport(heartbeats()),
                                     trust_env=False,
                                     timeout=httpx.Timeout(600.0, connect=5.0))
    t0 = time.time()
    res = await asyncio.wait_for(proxy.chat(chat_body(stream=True), {}),
                                 timeout=10.0)
    await proxy.aclose()
    await old.aclose()
    # one backend, avoided after the pre-output failure => clean 502 with
    # the overrun verdict carried through
    assert res.status_code == 502, f"keep-alive storm returned {res.status_code}"
    assert "overrun" in res.body.decode()
    # deadline = predicted TTFT + OVERRUN_GRACE_S (~3 s): the trip must be
    # prompt, bounded by the window itself
    assert time.time() - t0 < 8.0, "watchdog took too long to trip"


async def test_junk_200_body_is_relayed_but_not_learned(tmp_path):
    """Regression (final review N2): a 200 whose body is not a chat
    completion (junk / HTML / wrong endpoint) still recorded a learning
    sample - zero completion tokens with the whole wall time charged to
    prefill poisoned prefill_tps. The body must still be relayed to the
    client untouched; the learner must stay empty. A real completion right
    after must learn normally (positive control)."""
    st = mk_state("a", models=[MODEL])
    st.state = State.ONLINE_LOADED
    states = {"a": st}
    proxy = mk_proxy(states, tmp_path)
    old = proxy.client

    replies = [b'{"weird": [1, 2, 3]}',
               b'{"choices":[{"message":{"content":"hi"},'
               b'"finish_reason":"stop"}],'
               b'"usage":{"prompt_tokens":9,"completion_tokens":2}}']
    idx = {"n": 0}

    class _Seq(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            body = replies[min(idx["n"], len(replies) - 1)]
            idx["n"] += 1
            return httpx.Response(200,
                                  headers={"content-type": "application/json"},
                                  content=body)

    proxy.client = httpx.AsyncClient(transport=_Seq(), trust_env=False,
                                     timeout=httpx.Timeout(60.0))
    res1 = await proxy.chat(chat_body(), {})
    assert res1.status_code == 200 and b"weird" in res1.body, \
        "junk body was not relayed untouched"
    assert proxy.learner.get("a").n_samples == 0, \
        "a non-completion 200 taught the learner"

    res2 = await proxy.chat(chat_body(), {})
    assert res2.status_code == 200
    assert proxy.learner.get("a").n_samples == 1, \
        "a real completion after the junk one did not learn"
    await proxy.aclose()
    await old.aclose()


async def test_upstream_closes_stream_before_first_token_fails_over(
        fake_launcher, tmp_path):
    """Regression (final review A/F1): `except StopAsyncIteration` referenced
    an unbound `e` (Python deletes the exception name when a handler exits,
    and this one had no `as e`), so EVERY upstream that closed its SSE stream
    before the first generated token - an empty 200 body, the engine-crash /
    model-unload race - raised UnboundLocalError instead of _PreOutputError:
    no failover, a bare 500 to the client, and the in-flight handle leaked
    in st.active until the reaper (~660 s) phantom-fulling the backend."""
    a = fake_launcher(decode_tps=35)
    st_a = mk_state("a", base_url=a.base_url + "/v1", models=[MODEL],
                    seed_decode_tps=35)
    st_a.state = State.ONLINE_LOADED
    st_empty = mk_state("empty", models=[MODEL], seed_decode_tps=1000)
    st_empty.state = State.ONLINE_LOADED     # wins the first attempt
    states = {"empty": st_empty, "a": st_a}
    proxy = mk_proxy(states, tmp_path, stickiness_ttl_s=900)
    old = proxy.client
    prefix = st_empty.backend.base_url      # intercepted before any DNS

    class _Routed(httpx.AsyncBaseTransport):
        """The 'empty' backend answers 200 SSE that ends before any line;
        everything else goes to the real fake engines."""

        def __init__(self):
            self._fallback = httpx.AsyncHTTPTransport()

        async def handle_async_request(self, request):
            if str(request.url).startswith(prefix):
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"},
                    content=b"")
            return await self._fallback.handle_async_request(request)

    proxy.client = httpx.AsyncClient(transport=_Routed(), trust_env=False,
                                     timeout=httpx.Timeout(600.0, connect=5.0))
    res = await asyncio.wait_for(proxy.chat(chat_body(stream=True), {}),
                                 timeout=10.0)
    body = await collect(res.stream) if res.stream else res.body
    await proxy.aclose()
    await old.aclose()
    assert res.status_code == 200, \
        f"closed-before-first-token returned {res.status_code} (no failover)"
    assert res.backend_id == "a", "failover must land on the healthy backend"
    assert b"lorem" in body
    assert states["empty"].active == [], \
        "the closed-stream backend leaked its in-flight handle"


async def test_malformed_base_url_fails_over_not_bare_500(fake_launcher,
                                                          tmp_path):
    """Regression (final review A/F2): phase 1 caught only some httpx errors.
    httpx.InvalidURL (bad port in base_url) inherits from NEITHER HTTPError
    nor ValueError in current httpx - a bare Exception subclass - and
    httpx.RemoteProtocolError / UnsupportedProtocol were outside the caught
    set too. Each escaped _call()/chat() as a raw exception: bare 500 plus
    the in-flight slot leaked until the reaper, degrading capacity for ~11
    min per request. All must take the pre-output failover path to the
    healthy backend."""
    a = fake_launcher(decode_tps=35)
    st_a = mk_state("a", base_url=a.base_url + "/v1", models=[MODEL],
                    seed_decode_tps=35)
    st_a.state = State.ONLINE_LOADED
    st_port = mk_state("bad-port", base_url="http://127.0.0.1:notaport/v1",
                       models=[MODEL], seed_decode_tps=1000)
    st_port.state = State.ONLINE_LOADED
    st_gopher = mk_state("bad-scheme", base_url="gopher://127.0.0.1/v1",
                         models=[MODEL], seed_decode_tps=1000)
    st_gopher.state = State.ONLINE_LOADED
    # MAX_RETRIES = 2 => three attempts: two malformed backends fail over,
    # the healthy one serves.
    states = {"bad-port": st_port, "bad-scheme": st_gopher, "a": st_a}
    proxy = mk_proxy(states, tmp_path, stickiness_ttl_s=900)
    res = await asyncio.wait_for(proxy.chat(chat_body(stream=True), {}),
                                 timeout=15.0)
    body = await collect(res.stream) if res.stream else res.body
    await proxy.aclose()
    assert res.status_code == 200, \
        f"malformed base_url returned {res.status_code} (no failover)"
    assert res.backend_id == "a", "failover must land on the healthy backend"
    assert b"lorem" in body
    assert st_port.active == [] and st_gopher.active == [], \
        "a malformed-URL attempt leaked its in-flight handle"
