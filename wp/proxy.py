"""Request pipeline: auth -> model/alias resolution -> capability extraction ->
stickiness -> router dispatch -> upstream call (stream or not) -> learning.

Failover contract (mission):
  - connection-level failure or HTTP error BEFORE first output token:
    avoid that backend, re-queue on the router (bounded retries).
  - AFTER output has started: never failover. The stream is relayed as-is; on
    upstream error the client stream is terminated.
  - client disconnect: cancel upstream immediately, free the slot.

Streaming design: one shared async iterator over the upstream SSE lines.
  Phase 1 (pre-output, inside chat()): eagerly await the FIRST line with a
  watchdog deadline = predicted TTFT + grace. Overrun or error here raises
  _PreOutputError => safe failover.
  Phase 2 (post-dispatch): the returned async generator yields the first line
  then drains the same iterator. Errors here raise _PostOutputError semantics:
  the stream simply terminates (never re-routes).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid

import httpx

from .backends import BackendState, InFlightHandle, State, needs_swap
from .config import Config
from .router import Job, QueueShed, Router, capability_reason
from .stats import Learner, median

log = logging.getLogger("waypoint.proxy")

MAX_RETRIES = 2
OVERRUN_GRACE_S = 3.0
DEFAULT_TTFT_S = 30.0
# Proportional watchdog slack: the grace above is a FLOOR, and the real
# grace grows with the predicted window - see _ttft_deadline.
TTFT_SLACK_FRACTION = 0.30


class _PreOutputError(Exception):
    """Failure before any output reached the client: failover allowed.

    window_s/was_idle carry the overrun verdict's learning context (0.4.1):
    a TTFT-watchdog kill sets window_s to the deadline window it tripped on
    and was_idle to whether the backend was cold at dispatch, so chat() can
    teach the learner from censored overruns (warm dispatches only - an
    idle backend's kill conflates cold load with prefill; since 0.8.3 a
    model-swap dispatch counts as cold for the same reason). Every other
    pre-output failure leaves window_s at 0: nothing to learn."""

    def __init__(self, message: str, window_s: float = 0.0,
                 was_idle: bool = False):
        super().__init__(message)
        self.window_s = window_s
        self.was_idle = was_idle


def _ttft_deadline(handle: InFlightHandle, t_start: float) -> float:
    """Absolute watchdog deadline for the first GENERATED token.

    The predicted TTFT is a forecast, not a promise, and its error grows
    with the window itself: queue jitter, cache eviction and load-time
    variance are all proportional to size. A fixed grace (the old flat
    OVERRUN_GRACE_S) is generous for a 2 s prediction and fatal for a 30 s
    one - the live 0.4.0 fleet killed healthy 500 tok/s prefills at a 28.4 s
    deadline because s2 ran ~15% slower than the learned rate. Charge
    proportional slack instead: max(fixed grace, 30% of the predicted
    window). Small predictions keep the old behaviour exactly (the floor
    dominates); big predictions get room for their own variance. Trips that
    still happen under the wider window feed record_overrun() - a kill is
    information, not just a failover."""
    base = handle.first_token_expected_at or (t_start + DEFAULT_TTFT_S)
    window = max(base - t_start, 0.0)
    return base + max(OVERRUN_GRACE_S, TTFT_SLACK_FRACTION * window)


class _PostOutputError(Exception):
    """Failure after output started: failover forbidden."""


# Minimum chars/4 estimate size for a token-ratio hint (storm fix 3): the
# ratio engine-reported prompt_tokens / estimate is only a tokenizer signal
# when the estimate is sizeable - a 3-token probe prompt reads 2x or 0.5x
# from rounding alone, and averaging that into token_ratio would steer
# every prefill window. Below the floor the hint is withheld.
MIN_RATIO_SAMPLE_TOKENS = 32


def estimate_tokens(body: dict) -> int:
    """chars/4 heuristic; corrected by real usage numbers as the learner sees them.

    Defensive: junk shapes (non-list messages, non-dict entries, non-str
    text) are skipped rather than crashing the request pipeline."""
    chars = 0
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        msgs = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        t = part.get("text", "")
                        if isinstance(t, str):
                            chars += len(t)
                    elif part.get("type") == "image_url":
                        chars += 768
    return max(chars // 4, 1)


def needs_vision(body: dict) -> bool:
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return False
    for m in msgs:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list):
            if any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
                return True
    return False


def client_gen_cap(body: dict) -> float:
    """The hard generation cap the client set (max_tokens or
    max_completion_tokens); 0.0 when unset, junk, or non-finite.

    NaN and Infinity parse as JSON in Python but must never reach routing
    math (the context gate compares against them) or ETA math."""
    cap = body.get("max_tokens") or body.get("max_completion_tokens") or 0
    try:
        cap = float(cap)
    except (TypeError, ValueError):   # e.g. max_tokens: "lots" or {...}
        return 0.0
    return cap if cap > 0 and math.isfinite(cap) else 0.0


def predict_output_len(out_preds: list[float], body: dict, default: float) -> float:
    """Predicted TOTAL generated length for ETA scoring (reasoning included).

    The values passed in are per-backend robust length estimates
    (Learner.gen_len_estimate) - the same TOTAL-generated scale as
    decode_tps (all generated tokens per second) - so out_pred /
    decode_tps prices the whole generation, thinking time included. A
    visible-only estimate here would under-price every reasoning request.

    Aggregation is the MEDIAN across backends, not the mean (0.5.0
    workstream B): one box's contaminated or thin estimate must not drag
    the fleet's ETA - the same outlier resistance the per-backend window
    has, applied one layer up.

    Preference order: the learned estimate (what this fleet actually
    produces), capped by the client's max_tokens (a hard upper bound -
    engines count reasoning tokens against it), falling back to the
    configured default when nothing is known. The old code trusted
    max_tokens outright, so one client asking for 32768 tokens made every
    ETA ~32768/decode_tps (~5 minutes) while real responses ran ~200
    tokens.

    The caller picks the inputs: the fleet median, or a sticky session's
    own backend estimate - see fleet_out_pred (0.6.6).
    """
    learned = [m for m in out_preds if m and m > 0]
    est = median(learned) if learned else 0.0
    cap = client_gen_cap(body)
    if cap > 0:
        return min(cap, est) if est > 0 else cap
    return est if est > 0 else default


def fleet_out_pred(learner: Learner, states: dict[str, BackendState],
                   sticky: str, body: dict, default: float) -> float:
    """Predicted TOTAL generated length for ETA scoring: sticky-aware (0.6.6).

    A session that resolved to a sticky backend is priced on THAT backend's
    learned length estimate: it is the box that will actually generate this
    conversation's next reply, so its window mirrors the traffic sticky
    sessions receive, and it self-corrects as completions flow in. The fleet
    MEDIAN across backends (0.5.0 workstream B) stays the fallback -
    non-sticky requests, and a sticky box with no length evidence yet, behave
    exactly as before.

    Why: the fleet median only reflects boxes that are RECEIVING traffic
    right now. Under a skewed mix (one busy box; quiet boxes whose windows
    are stale from an earlier regime) the median prices long-form generations
    at the quiet boxes' short median - live observation (Dec 2026): fleet
    median 256 tokens while the busy box's own median was 876, and the ETA
    ratio ran 2.4-3.2 on traffic generating 1200-10000 tokens. The sticky
    box's estimate tracks the traffic its sessions actually get - which is
    the traffic this request will get too.
    """
    preds = [learner.gen_len_estimate(st.id, fallback=default)
             for st in states.values()]
    if sticky:
        est = learner.gen_len_estimate(sticky, fallback=default)
        if est > 0:
            preds = [est]
    return predict_output_len(preds, body, default)


def _sse_line_info(line: str) -> tuple[bool, bool, dict | None]:
    """Normalise one OpenAI-compatible chat-completions SSE line into the
    internal representation (has_visible_output, has_reasoning, usage|None).

    This is the protocol adapter boundary: everything engine- and
    model-specific about streaming SSE lives HERE, and the rest of the
    pipeline (watchdog, token accounting, learning) only ever sees this
    normalised triple. The OpenAI chat-completions wire protocol is the only
    one Waypoint speaks; a future Anthropic/Gemini adapter would normalise
    into this same shape at its own boundary (see the 2026-12-22
    compatibility audit).

    Conventions covered, none model-specific:
      - visible output: `delta.content` (str or parts list - truthiness is
        enough, the payload is relayed untouched), `delta.tool_calls`
        (streaming tool calls) and the legacy `delta.function_call`.
      - reasoning: `delta.reasoning_content` (DeepSeek API, vLLM/SGLang
        reasoning parsers, llama.cpp's deepseek format) or `delta.reasoning`
        (vLLM's documented delta field, several gateways). Reasoning is
        generation: it counts as backend progress for the watchdog and as
        generated tokens for learning, on its own scale (see
        _generated_token_counts). Engines using yet other field names are
        not detected - adding one is a one-line change here.
      - usage: the OpenAI-standard `usage` object when a chunk carries one
        (stream_options.include_usage); extra detail objects are ignored.
    Real engines interleave keep-alive comments (": ping"), role-only chunks
    and empty deltas with output: those are NOT output, must not set TTFT
    and must not count as tokens. Unknown/future fields are ignored, and
    junk shapes of every kind are tolerated, never raised.
    """
    if not line.startswith("data:"):
        return False, False, None
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return False, False, None
    try:
        obj = json.loads(data)
    except ValueError:
        return False, False, None
    if not isinstance(obj, dict):
        return False, False, None
    has_content = has_reasoning = False
    for ch in obj.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        delta = ch.get("delta")
        if not isinstance(delta, dict):
            continue
        if (delta.get("content") or delta.get("tool_calls")
                or delta.get("function_call")):
            has_content = True
        r = delta.get("reasoning_content")
        if not (isinstance(r, str) and r):
            r = delta.get("reasoning")
        if isinstance(r, str) and r:
            has_reasoning = True
    usage = obj.get("usage")
    return has_content, has_reasoning, (usage if isinstance(usage, dict) else None)


def _sse_chunk_content(line: str) -> bool:
    """True when an SSE line carries visible output (text, tool-call or
    legacy function-call deltas). Reasoning deltas do NOT count: they are
    generated, but not client-visible.
    """
    return _sse_line_info(line)[0]


def _sse_chunk_reasoning(line: str) -> bool:
    """True when an SSE line carries a reasoning delta (thinking models)."""
    return _sse_line_info(line)[1]


def _usage_counts(usage) -> tuple[int | None, int | None, int | None]:
    """(completion_total, visible, prompt) parsed from a usage dict; every
    element None when absent or junk. completion_tokens counts ALL generated
    tokens (reasoning included); the reasoning split comes from
    completion_tokens_details.reasoning_tokens when the engine reports it.
    """
    if not isinstance(usage, dict):
        return None, None, None

    def _num(v):
        try:
            n = int(v)
            return n if n >= 0 else None
        except (TypeError, ValueError, OverflowError):
            # OverflowError: int(float("inf")). Python's json.loads parses
            # the bare Infinity literal by default and Python engines emit
            # it (json.dumps(float("inf"))); NaN raises ValueError (caught)
            # but Infinity used to escape here - past router.finish and the
            # failover guards: bare 500 plus a leaked in-flight slot.
            return None

    prompt = _num(usage.get("prompt_tokens"))
    total = _num(usage.get("completion_tokens"))
    visible = None
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        r = _num(details.get("reasoning_tokens"))
        if r is not None and total is not None:
            visible = max(total - r, 0)
    return total, visible, prompt


def _cached_prompt_tokens(usage) -> int | None:
    """Prompt tokens the engine served from its prompt cache, or None when
    the engine does not report it. OpenAI-standard location:
    usage.prompt_tokens_details.cached_tokens (verified on Strata 0.1.79:
    0 on a cold prompt, 31/35 on an identical repeat). Kept separate from
    _usage_counts so the three-value contract every caller unpacks stays
    stable. Junk shapes yield None - the learner then falls back to its
    plausibility cap instead of guessing."""
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        return None
    try:
        n = int(details.get("cached_tokens"))
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n >= 0 else None


def _estimate_response_tokens(obj) -> tuple[int, int]:
    """(total_generated, visible) estimated from a parsed non-stream chat
    completion body, for engines that omit `usage` there. Same chars/4
    heuristic as prompt estimation: message.content is the visible part;
    message.reasoning_content (thinking engines), tool-call names/arguments
    and the legacy function_call shape are generated but not visible.
    Junk shapes yield (0, 0) - the caller keeps its unknown-usage path."""
    if not isinstance(obj, dict):
        return 0, 0
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return 0, 0
    ch = choices[0]
    if not isinstance(ch, dict):
        return 0, 0
    msg = ch.get("message")
    if not isinstance(msg, dict):
        return 0, 0

    def _n(v) -> int:
        return len(v) // 4 if isinstance(v, str) else 0

    visible = _n(msg.get("content"))
    # reasoning field name varies by engine: reasoning_content (Strata,
    # DeepSeek, llama.cpp deepseek format) vs reasoning (Ollama, vLLM).
    # The stream normaliser (_sse_line_info) accepts both; mirror that
    # here so a thinking engine's non-stream body is not under-counted.
    reasoning = msg.get("reasoning_content")
    if not isinstance(reasoning, str):
        reasoning = msg.get("reasoning")
    total = visible + _n(reasoning)
    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                fn = tc["function"]
                total += _n(fn.get("name")) + _n(fn.get("arguments"))
    fc = msg.get("function_call")
    if isinstance(fc, dict):
        total += _n(fc.get("name")) + _n(fc.get("arguments"))
    return total, visible


def _generated_token_counts(usage: dict | None, content_chunks: int,
                            reasoning_chunks: int) -> tuple[int, int, int | None]:
    """(total_generated, visible, prompt|None) for learning from a stream.

    Real usage metadata wins when the engine sent it in-stream; otherwise the
    chunk-count heuristic stands (one SSE chunk ~= one generated token,
    counted per kind - reasoning included in the total). When usage gives a
    total without a reasoning split, the chunk-count share scales the total
    onto the visible scale. Everything defensive: junk usage falls back to
    the counts.
    """
    total_u, vis_u, prompt = _usage_counts(usage)
    chunk_total = content_chunks + reasoning_chunks
    if total_u is None:
        return chunk_total, content_chunks, prompt
    visible = vis_u
    if visible is None:
        visible = (int(round(total_u * content_chunks / chunk_total))
                   if chunk_total > 0 else total_u)
    return total_u, min(max(visible, 0), total_u), prompt


def _sse_chunk_finished(line: str) -> bool:
    """True for the terminal chunk carrying a finish_reason (even if empty).
    Junk-tolerant like the rest of the normaliser: this runs on every line
    before the first generated delta, so a malformed engine frame must not
    crash the watchdog loop."""
    if not line.startswith("data:"):
        return False
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return False
    try:
        obj = json.loads(data)
    except ValueError:
        return False
    if not isinstance(obj, dict):
        return False
    choices = obj.get("choices")
    if not isinstance(choices, list):
        return False
    for ch in choices:
        if isinstance(ch, dict) and ch.get("finish_reason"):
            return True
    return False


def session_key(body: dict, headers) -> str:
    explicit = headers.get("x-waypoint-session")
    if explicit:
        return explicit
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        msgs = []
    prefix = json.dumps(msgs[:2], sort_keys=True)[:4000]
    return hashlib.sha256(prefix.encode()).hexdigest()[:16]


class ProxyResult:
    def __init__(self, status_code: int, body: bytes | None = None,
                 stream=None, backend_id: str = "", note: str = "",
                 extra_headers: dict[str, str] | None = None):
        self.status_code = status_code
        self.body = body
        self.stream = stream
        self.backend_id = backend_id
        self.note = note
        # response headers the way out must carry beyond the standard set
        # (0.5.1: Retry-After on a queue shed - the client acts on it)
        self.extra_headers = extra_headers or {}


class Proxy:
    def __init__(self, config: Config, states: dict[str, BackendState],
                 router: Router, learner: Learner, prober=None):
        self.config = config
        self.states = states
        self.router = router
        self.learner = learner
        self.prober = prober          # optional: passive failure marking
        self.sessions: dict[str, tuple[str, float]] = {}   # key -> (backend_id, ts)
        # trust_env=False: home-lab router talks LAN-direct; never route backend
        # traffic through ambient HTTP(S)_PROXY settings (also dodges httpx
        # NO_PROXY parsing quirks on some Python versions).
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(config.settings.request_timeout_s, connect=5.0),
            trust_env=False)

        router.waker = self.wake_backend

    async def wake_backend(self, backend_id: str, model: str) -> bool:
        """Load a cold engine with a one-token completion."""
        st = self.states.get(backend_id)
        if st is None:
            return False
        b = st.backend
        wire = (st.client_models().get(model, model)
                or (b.models[0] if b.models else ""))
        headers = {}
        key = b.resolved_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        resp = await self.client.post(
            b.base_url.rstrip("/") + "/chat/completions", headers=headers,
            json={"model": wire, "max_tokens": 1,
                  "messages": [{"role": "user", "content": "hi"}]})
        return resp.status_code < 300

    # ---------- model / alias resolution ----------
    def resolve_model(self, requested: str) -> tuple[str, str | None]:
        s = self.config.settings
        if requested in ("auto", "fast", "best"):
            model = s.default_model
            if not model:
                models = set()
                for b in self.config.backends:
                    if not b.enabled:
                        continue
                    st = self.states.get(b.id)
                    models.update(st.client_models() if st else b.client_models())
                if len(models) == 1:
                    model = next(iter(models))
            return model or "", requested
        return requested, None

    def capable_states(self, job: Job) -> list[BackendState]:
        """Backends that could serve this request RIGHT NOW: enabled, not
        offline, tools/vision/model capable, and passing the window gate.
        ONE filter - capability_reason, shared with ETA routing, so a box
        excluded here is excluded on every path."""
        return [st for st in self.states.values()
                if st.state != State.OFFLINE
                and not capability_reason(st, job, self.learner)]

    def offline_fits(self, job: Job) -> list[BackendState]:
        """Backends the request FITS but are merely OFFLINE right now.

        The queue-ride case (0.7.2): OFFLINE is a reboot in progress, not
        a config decision - enabled=False is the owner's choice and does
        not count. When the only fitting backends are offline, the
        request queues behind them on the existing deadline machinery and
        dispatches the moment the prober brings one back. Avoided ids are
        excluded: the router would never dispatch to them even after they
        return, so queueing behind one would burn the deadline for
        nothing."""
        out = []
        for st in self.states.values():
            if st.state != State.OFFLINE or st.id in job.avoid:
                continue
            if not capability_reason(st, job, self.learner):
                out.append(st)
        return out

    def _window_numbers(self, st: BackendState, job: Job) -> str:
        """The gate's own arithmetic, for the 503 message: the estimate is
        the chars/4 input scaled by the backend's learned token_ratio (the
        same correction context_gate applies), so the client sees the
        numbers the verdict was built on."""
        ctx = st.eff("max_context")
        ratio = self.learner.get(st.id).token_ratio
        est = job.input_tokens * (ratio if ratio > 0 else 1.0)
        return f"est {est:.0f} > window {ctx}"

    def _no_capable_detail(self, job: Job) -> tuple[str, bool]:
        """Per-backend why-not for the no-capable 503 (0.7.2): the bare
        message used to send 14 retries of a 100k-token request with no
        hint of WHO failed WHAT. Returns (detail, hint): detail is
        "box-a: context too large (est 138321 > window 131072); box-b:
        offline"; hint is non-empty when EVERY blocker is the context
        window - the one case the client can act on without new
        information (compact the conversation)."""
        parts: list[str] = []
        gate_only = True
        n = 0
        for st in self.states.values():
            b = st.backend
            if not b.enabled:
                parts.append(f"{b.id}: disabled")
                gate_only = False
                n += 1
                continue
            reason = capability_reason(st, job, self.learner)
            offline = st.state == State.OFFLINE
            if offline and not reason:
                parts.append(f"{b.id}: offline (would fit)")
                continue
            if reason:
                if reason.startswith("context too large"):
                    parts.append(f"{b.id}: {reason} "
                                 f"({self._window_numbers(st, job)})"
                                 + (", offline" if offline else ""))
                else:
                    parts.append(f"{b.id}: {reason}"
                                 + (", offline" if offline else ""))
                    gate_only = False
                n += 1
        hint = "compact the conversation" if n and gate_only else ""
        return "; ".join(parts), hint

    def pick_alias_backend(self, alias: str, job: Job) -> BackendState | None:
        cands = [st for st in self.capable_states(job) if st.id not in job.avoid]
        if not cands:
            return None
        if alias == "fast":
            def speed(st):
                stats = self.learner.get(st.id)
                return stats.decode_tps or st.backend.seed_decode_tps
            return max(cands, key=speed)
        if alias == "best":
            order = self.config.settings.best_order      # user-configured (rule 5)
            for bid in order:
                hit = next((st for st in cands if st.id == bid), None)
                if hit:
                    return hit
            return max(cands, key=lambda st: st.backend.quality)
        return None    # "auto" => ETA routing

    # ---------- stickiness ----------
    def sticky_backend(self, key: str) -> str:
        ent = self.sessions.get(key)
        if ent and time.time() - ent[1] < self.config.settings.stickiness_ttl_s:
            return ent[0]
        return ""

    def remember_session(self, key: str, backend_id: str) -> None:
        # lazy sweep: expired keys are already ignored by sticky_backend, so
        # dropping them early changes nothing observable - it just stops the
        # dict growing one entry per conversation forever.
        if len(self.sessions) > 256:
            ttl = self.config.settings.stickiness_ttl_s
            cutoff = time.time() - ttl
            for k in [k for k, (_, ts) in self.sessions.items() if ts < cutoff]:
                del self.sessions[k]
        self.sessions[key] = (backend_id, time.time())

    # ---------- main ----------
    async def chat(self, body: dict, headers) -> ProxyResult:
        requested = body.get("model", "")
        model, alias = self.resolve_model(requested)
        if not model:
            return ProxyResult(400, json.dumps({"error": {
                "message": f"cannot resolve model '{requested}': set settings.default_model "
                           f"or request a concrete model id",
                "type": "invalid_request_error"}}).encode(), note="alias-unresolved")

        in_tokens = estimate_tokens(body)
        skey = session_key(body, headers)
        sticky = self.sticky_backend(skey)

        # ETA scale: TOTAL generated length (reasoning included), matching
        # decode_tps which learns the all-generated rate. The visible-only
        # out_tokens_mean stays a display/client-expectation figure. Per
        # backend the prediction is the robust recency-aware window median
        # (0.5.0 workstream B); aggregation is sticky-aware (0.6.6) - see
        # fleet_out_pred.
        out_pred = fleet_out_pred(self.learner, self.states, sticky, body,
                                  self.config.settings.output_len_default)

        job = Job(rid=f"j_{uuid.uuid4().hex[:10]}", input_tokens=in_tokens,
                  output_pred=float(out_pred), gen_cap=client_gen_cap(body),
                  needs_tools=bool(body.get("tools")),
                  needs_vision=needs_vision(body), model=model,
                  session_key=skey, sticky_preferred=sticky)

        last_err = ""
        try:
            for attempt in range(MAX_RETRIES + 1):
                live = [st for st in self.capable_states(job)
                        if st.id not in job.avoid]
                ride = False
                if not live:
                    offline = self.offline_fits(job)
                    if offline:
                        # Queue-ride (0.7.2 storm fix): the only backends
                        # that fit are merely OFFLINE - a reboot in
                        # progress, not a config decision. Fall through to
                        # router.submit below: the job waits on the
                        # existing deadline machinery (floor
                        # queue_max_wait_s) and the prober's state_change
                        # re-pump dispatches it the moment one returns.
                        # The old bare 503 made the client say
                        # "continue" by hand after every backend restart.
                        ride = True
                        if attempt == 0:
                            log.warning(
                                "no capable backend for model=%s: %s "
                                "offline (would fit) - queueing behind them",
                                model,
                                ", ".join(st.id for st in offline))
                    elif attempt == 0:
                        detail, hint = self._no_capable_detail(job)
                        msg = f"no capable backend for model={model}"
                        if detail:
                            msg += f": {detail}"
                        if hint:
                            msg += f" - try: {hint}"
                        await self.router.record_no_capable(job, msg)
                        return ProxyResult(503, json.dumps({"error": {
                            "message": msg,
                            "type": "server_error"}}).encode(),
                            note="no-capable-backend")
                    else:
                        # Terminal client-visible failure (0.6.0): the last
                        # attempt's finish() already ran with the handle
                        # detached, so the observation ring gets its error row
                        # here. backend_id is bound to that last attempt -
                        # attempt > 0 implies at least one dispatch happened.
                        self.router.record_outcome_error(job.rid, job.model,
                                                         backend_id)
                        return ProxyResult(502, json.dumps({"error": {
                            "message": f"all backends failed pre-output: {last_err}",
                            "type": "server_error"}}).encode(),
                            note="exhausted-retries")
                if not ride and alias and alias != "auto":
                    st = self.pick_alias_backend(alias, job)
                    if st is None:
                        detail, hint = self._no_capable_detail(job)
                        msg = f"no capable backend for '{alias}' (model={model})"
                        if detail:
                            msg += f": {detail}"
                        if hint:
                            msg += f" - try: {hint}"
                        await self.router.record_no_capable(job, msg)
                        return ProxyResult(503, json.dumps({"error": {
                            "message": msg,
                            "type": "server_error"}}).encode(),
                            note="no-capable-backend")
                    handle = InFlightHandle(rid=job.rid, dispatched_at=time.time(), eta_total_s=60.0)
                    st.active.append(handle)
                    job.handle = handle
                    job.backend_id = st.id          # so finish()/cleanup can find it
                    backend_id = st.id
                else:
                    try:
                        backend_id, st, handle, _bd = await self.router.submit(job)
                    except QueueShed as shed:
                        # Retryable admission refusal (0.5.1): the fixed queue
                        # cap used to end the request here with a terminal
                        # 502 after ~120 s of zombie waiting. A shed says
                        # "the queue is saturated RIGHT NOW" - answer 429 +
                        # Retry-After (drain-based) and let the client retry.
                        # Does NOT consume an attempt: the job never touched
                        # a backend, so this is not a failed attempt of it.
                        return ProxyResult(
                            429, json.dumps({"error": {
                                "message": (f"queue saturated: {shed.reason}; "
                                            f"retry after {shed.retry_after_s:.0f}s"),
                                "type": "rate_limit_error"}}).encode(),
                            note="queue-shed",
                            extra_headers={"Retry-After":
                                           str(max(1, math.ceil(shed.retry_after_s)))})
                    except (TimeoutError, RuntimeError) as e:
                        return ProxyResult(502, json.dumps({"error": {
                            "message": f"router could not dispatch: {e}",
                            "type": "server_error"}}).encode(), note="exhausted-retries")

                t_start = time.time()
                try:
                    result = await self._call(st, body, job, handle, t_start, skey)
                    result.backend_id = backend_id
                    if self.prober and result.status_code < 400:
                        self.prober.note_success(backend_id)
                    return result
                except _PreOutputError as e:
                    last_err = str(e)
                    job.avoid.add(backend_id)
                    if self.prober:
                        self.prober.note_request_failure(backend_id, str(e))
                    await self.router.finish(job)
                    if (e.window_s > 0 and not e.was_idle
                            and self.states.get(st.id) is st):
                        # Censored-overrun learning (0.4.1 fix 3): a TTFT
                        # watchdog kill on a WARM dispatch bounds this
                        # backend's prefill speed from above. The kill was
                        # information the old code threw away - the poisoned
                        # priors never self-corrected because killed attempts
                        # never reach record_request. Idle dispatches (and,
                        # since 0.8.3, model-swap dispatches) are excluded:
                        # their window conflates cold load with prefill, so
                        # a wake-slow kill must not teach a prefill rate.
                        # prompt_tokens is the chars/4 estimate
                        # (job.input_tokens): the engine never answered, so
                        # its real count is unknowable - the estimate is
                        # learner-corrected over time like every prediction.
                        self.learner.record_overrun(backend_id,
                                                    prompt_tokens=job.input_tokens,
                                                    window_s=e.window_s)
                    # The job is re-queued on the next attempt and must look
                    # FRESH to the router: with the old dispatch still attached
                    # (event set, backend_id/handle pointing at the failed
                    # attempt), submit() returns instantly with the SAME
                    # backend and a handle whose TTFT deadline already passed -
                    # instant watchdog overrun, no failover, 502 (the live
                    # 03:05 cascade). finish() above needs the old values, so
                    # clear them only afterwards.
                    job._event.clear()
                    job.backend_id = None
                    job.handle = None
                    log.warning("backend %s pre-output failure (%s); attempt %d/%d",
                                backend_id, last_err, attempt + 1, MAX_RETRIES + 1)
                    continue
                except _PostOutputError as e:
                    await self.router.finish(job)
                    log.error("backend %s failed mid-stream: %s (no failover after output)", backend_id, e)
                    return ProxyResult(500, json.dumps({"error": {
                        "message": f"upstream {backend_id} failed mid-stream: {e}",
                        "type": "server_error"}}).encode(), backend_id=backend_id,
                        note="post-output-error")
        except asyncio.CancelledError:
            # client disconnect while queued or pre-output: free whatever we hold
            if job.backend_id and job.handle and not job.handle.done:
                st = self.states.get(job.backend_id)
                if st is not None:   # backend deleted mid-flight: nothing to free
                    job.handle.done = True
                    try:
                        st.active.remove(job.handle)
                    except ValueError:
                        pass
                # The dispatch already recorded a decision row: unstamped it
                # would show "~running" forever on the dashboard for a
                # request the client abandoned (disconnect during prefill,
                # before gen() ever ran). The slot is already free; a failed
                # stamp is cosmetic and must not block the teardown.
                try:
                    await self.router.stamp_cancelled(job)
                except Exception:  # noqa: BLE001 - teardown must not raise
                    pass
            raise
        return ProxyResult(502, json.dumps({"error": {
            "message": f"all backends failed pre-output: {last_err}",
            "type": "server_error"}}).encode(), note="exhausted-retries")

    # ---------- upstream calls ----------
    async def _call(self, st: BackendState, body: dict, job: Job,
                    handle: InFlightHandle, t_start: float, skey: str) -> ProxyResult:
        b = st.backend
        url = b.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        key = b.resolved_key()
        if key:                       # keyless LAN engines are legitimate
            headers["Authorization"] = f"Bearer {key}"
        payload = dict(body)
        payload["model"] = st.client_models().get(job.model, job.model)
        # A dispatch into a box resident on a DIFFERENT model is cold too
        # (0.8.3): the engine must evict + load before the first token, so
        # a TTFT kill there conflates swap time with prefill - it is
        # excluded from overrun learning exactly like an idle dispatch.
        was_idle = st.state == State.ONLINE_IDLE or needs_swap(st, job.model)

        streaming = bool(body.get("stream"))
        try:
            req = self.client.build_request("POST", url, json=payload, headers=headers)
            if streaming:
                # SSE servers send response headers on acceptance, so the
                # predicted-first-token clock is the right watchdog for the
                # connect+headers wait: a black-holed stream must fail over
                # here, not at the global request timeout.
                deadline = _ttft_deadline(handle, t_start)
                resp = await asyncio.wait_for(self.client.send(req, stream=True),
                                              timeout=max(deadline - time.time(), 0.1))
            else:
                # Non-streaming: headers legitimately arrive only when
                # generation completes, so no TTFT window applies here -
                # the httpx client timeout is the backstop.
                resp = await self.client.send(req, stream=True)
        except asyncio.TimeoutError as e:
            raise _PreOutputError(
                f"overrun: no response within predicted TTFT "
                f"({deadline - t_start:.1f}s window)",
                window_s=deadline - t_start, was_idle=was_idle) from e
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, OSError) as e:
            raise _PreOutputError(f"connect failed: {type(e).__name__}: {e}") from e
        except httpx.TimeoutException as e:
            raise _PreOutputError(f"timeout waiting upstream: {type(e).__name__}") from e
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            # HTTPError base class - everything the client can raise before
            # output (UnsupportedProtocol on a gopher:// base_url,
            # RemoteProtocolError from a responder that violates HTTP, pool
            # errors) - plus InvalidURL, which in current httpx inherits from
            # NEITHER (a bad port or scheme in base_url raises it before any
            # connection). All are pre-output: fail over instead of escaping
            # _call()/chat() as a bare 500 with the in-flight slot leaked
            # until the reaper (~660 s).
            raise _PreOutputError(
                f"upstream request failed: {type(e).__name__}: {e}") from e

        try:
            if resp.status_code >= 500:
                await resp.aclose()
                raise _PreOutputError(f"HTTP {resp.status_code} from upstream")
            # 3xx INCLUDED: a base_url typo pointing at a redirecting
            # endpoint used to slip past both guards and get its body
            # returned as a 200 completion - silent success on an HTML
            # redirect page. Relay the status untouched, like a 4xx.
            if resp.status_code >= 300:
                body_b = await resp.aread()
                await resp.aclose()
                await self.router.finish(job)
                return ProxyResult(resp.status_code, body_b)

            if body.get("stream"):
                return await self._stream(resp, st, job, handle, t_start, skey, was_idle)

            r = await resp.aread()
            await resp.aclose()
            try:
                resp_obj = json.loads(r)
            except Exception:  # noqa: BLE001
                resp_obj = {}
            usage = ((resp_obj.get("usage") or {})
                     if isinstance(resp_obj, dict) else {})
            # usage.completion_tokens counts ALL generated tokens (reasoning
            # included); the reasoning split comes from the details object
            # when the engine reports it. No usage / no split: the completion
            # count is all we have (old semantics: it fed the length means).
            total_u, vis_u, prompt_u = _usage_counts(usage)
            if total_u is None:
                # engines that omit usage on non-stream responses: estimate
                # from the response text (chars/4) instead of recording zero
                # tokens and charging the whole wall time to prefill.
                est_total, est_vis = _estimate_response_tokens(resp_obj)
                if est_total > 0:
                    total_u, vis_u = est_total, est_vis
            # Only a body that actually looks like a chat completion may
            # teach the learner. Junk behind a 200 (HTML from a wrong port,
            # a proxy error page, non-JSON) carries no completion accounting:
            # recording it charged the whole wall time to prefill and
            # poisoned prefill_tps for an otherwise healthy box. The body is
            # still relayed to the client untouched.
            if isinstance(resp_obj, dict) and ("choices" in resp_obj
                                               or "usage" in resp_obj):
                self._record_learning(st, job, t_start, was_idle,
                                      prompt=prompt_u, completion=total_u,
                                      visible=vis_u if vis_u is not None else total_u,
                                      cached_tokens=_cached_prompt_tokens(usage))
            # outcome="done": the adaptive queue deadline learns from jobs
            # that ran to completion - a non-stream success is one (the
            # router's lifetime gate excludes censored samples otherwise).
            await self.router.finish(job, outcome="done")
            self.remember_session(skey, b.id)
            return ProxyResult(200, r)
        except _PreOutputError:
            await resp.aclose()
            raise
        except (httpx.HTTPError, OSError) as e:
            await resp.aclose()
            # status line arrived (pre-output) => safe failover
            raise _PreOutputError(f"{type(e).__name__}: {e}") from e
        except asyncio.CancelledError:
            # client disconnect while we hold an open upstream response
            # (non-stream aread(), or the dispatch->first-token window):
            # close it so the backend sees the TCP close and stops
            # generating instead of running a full answer for a dead
            # client. Best-effort - a failed close must not mask the
            # cancellation. (chat()'s handler then frees the slot.)
            try:
                await resp.aclose()
            except Exception:  # noqa: BLE001
                pass
            raise

    async def _stream(self, resp, st: BackendState, job: Job, handle: InFlightHandle,
                      t_start: float, skey: str, was_idle: bool) -> ProxyResult:
        b = st.backend
        it = resp.aiter_lines().__aiter__()

        # ---- phase 1: eagerly get the first GENERATED SSE line ----
        # Keep-alive comments, role-only chunks and empty deltas are not
        # output: they must not set TTFT nor count as tokens. They are held
        # in `pending` and relayed (in order) before the first generated
        # chunk. Reasoning deltas ARE generation: a thinking model emits
        # them before any visible content, and the old content-only check
        # mistook a healthy reasoning phase for a stall (false failover).
        deadline = _ttft_deadline(handle, t_start)
        pending: list[str] = []
        first_line: str | None = None
        first_token_at: float | None = None
        try:
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    # Keep-alive storm: every __anext__ returns fast, so the
                    # wait_for timeout below never fires even though the TTFT
                    # window passed with no generated line (and `pending`
                    # would grow without bound). Same verdict as a timeout.
                    raise _PreOutputError(
                        f"overrun: no first token within predicted TTFT "
                        f"({deadline - t_start:.1f}s window; upstream sent "
                        f"only keep-alive/role-only lines)",
                        window_s=deadline - t_start, was_idle=was_idle)
                line = await asyncio.wait_for(it.__anext__(), timeout=remaining)
                handle.last_tick = time.time()
                if (_sse_chunk_content(line) or _sse_chunk_reasoning(line)
                        or _sse_chunk_finished(line)):
                    first_line = line
                    first_token_at = time.time()
                    handle.first_token_at = first_token_at
                    break
                pending.append(line)
        except _PreOutputError:
            await resp.aclose()
            raise
        except asyncio.TimeoutError as e:
            await resp.aclose()
            raise _PreOutputError(
                f"overrun: no first token within predicted TTFT "
                f"({deadline - t_start:.1f}s window)",
                window_s=deadline - t_start, was_idle=was_idle) from e
        except StopAsyncIteration as e:
            # bind e: this used to reference an unbound name (the other
            # handlers' `as e` are gone by now), so every upstream that
            # closed its SSE stream before the first generated token raised
            # UnboundLocalError instead of _PreOutputError - no failover, a
            # bare 500, and the in-flight handle leaked until the reaper.
            await resp.aclose()
            raise _PreOutputError("upstream closed before first token") from e
        except (httpx.HTTPError, OSError) as e:
            await resp.aclose()
            raise _PreOutputError(f"{type(e).__name__}: {e}") from e
        except asyncio.CancelledError:
            # client disconnect during the TTFT wait (phase 1): the upstream
            # is mid-generation for a client that is already gone. Close the
            # response so the backend stops instead of finishing a full
            # answer nobody will read. Best-effort close, then propagate -
            # chat()'s handler frees the slot and stamps the decision.
            try:
                await resp.aclose()
            except Exception:  # noqa: BLE001
                pass
            raise

        content_chunks = 0
        reasoning_chunks = 0
        stream_usage: dict | None = None
        started = False

        async def gen():
            nonlocal content_chunks, reasoning_chunks, stream_usage, started
            # Why the stream ended: None/"done" = completed normally,
            # "cancelled" = the client walked away, "upstream_error" = the
            # engine broke mid-stream. Recorded on the decision row so the
            # dashboard can mark abandoned requests instead of showing a
            # short "actual" beside a full-response ETA - which reads as a
            # prediction miss but never was one: the request just stopped.
            outcome = None
            try:
                # relay what phase 1 consumed (heartbeats) then the first token
                for ln in pending:
                    yield _as_sse_bytes(ln)
                has_c, has_r, usage = _sse_line_info(first_line)
                content_chunks += 1 if has_c else 0
                reasoning_chunks += 1 if has_r else 0
                if usage:
                    stream_usage = usage
                yield _as_sse_bytes(first_line)
                started = True
                async for line in it:
                    handle.last_tick = time.time()   # sign of life for the reaper
                    has_c, has_r, usage = _sse_line_info(line)
                    # real chunks only, counted per kind: heartbeats and
                    # empty deltas are not tokens; reasoning chunks ARE
                    # generated tokens (on the total scale, not visible)
                    content_chunks += 1 if has_c else 0
                    reasoning_chunks += 1 if has_r else 0
                    if usage:
                        stream_usage = usage
                    yield _as_sse_bytes(line)
                # normal completion
                total, visible, prompt = _generated_token_counts(
                    stream_usage, content_chunks, reasoning_chunks)
                self._record_learning(st, job, t_start, was_idle, prompt=prompt,
                                      completion=total, visible=visible,
                                      first_token_at=first_token_at,
                                      cached_tokens=_cached_prompt_tokens(stream_usage))
                self.remember_session(skey, b.id)
                outcome = "done"
            except (httpx.HTTPError, OSError) as e:
                outcome = "upstream_error"
                log.error("stream error from %s after output started: %s", b.id, e)
            except (asyncio.CancelledError, GeneratorExit):
                # client disconnect: cancellation lands here when the task
                # was suspended in __anext__, or as GeneratorExit when the
                # generator's finalizer closes it at a yield. Verdict set,
                # exception propagated - teardown below is unchanged.
                outcome = "cancelled"
                raise
            finally:
                # Teardown order is load-bearing (zombie-slot deadlock fix):
                # release_slot() is synchronous - a client-disconnect
                # cancellation lands as CancelledError at the first await
                # below, and a handle left in st.active keeps the box "full"
                # forever. finish() re-releases (idempotent), stamps the
                # measured duration and re-pumps the queue. aclose() on an
                # already-dead connection raises; it must never skip or mask
                # the release.
                self.router.release_slot(job)
                try:
                    await self.router.finish(job, outcome=outcome)
                except Exception as e:  # noqa: BLE001 - teardown must not raise
                    log.warning("stream teardown bookkeeping failed for %s: %s",
                                job.rid, e)
                try:
                    await resp.aclose()
                except Exception:  # noqa: BLE001
                    pass

        return ProxyResult(200, None, stream=gen())

    # ---------- learning ----------
    def _record_learning(self, st: BackendState, job: Job, t_start: float, was_idle: bool,
                         prompt: int | None = None, completion: int | None = None,
                         visible: int | None = None,
                         first_token_at: float | None = None,
                         cached_tokens: int | None = None) -> None:
        """completion = ALL generated tokens (reasoning included); visible =
        the client-visible part (None = unknown, assumed equal to completion).
        first_token_at = the first GENERATED delta (reasoning or content):
        prefill ends there and the decode window starts there, so reasoning
        time is never charged to prompt processing (§2.2 of the
        2026-12-22 investigation). cached_tokens = engine-reported prompt-cache
        hit (None = unreported): cache-dominated samples are excluded from
        prefill learning (§2.3 - the s2 overprediction)."""
        if self.states.get(st.id) is not st:
            # backend deleted while this request was in flight: the DELETE
            # handler already purged its learned stats - recording now would
            # re-create an orphan row that survives every restart.
            return
        try:
            now = time.time()
            if first_token_at is None and completion:
                # non-stream: only the total wall time is known (wake +
                # prefill + decode). When the engine was idle at dispatch,
                # split the wake off using learned/seed rates and record it
                # as a cold sample - otherwise the wake folds into the
                # decode estimate and poisons it (s2 incident).
                total = max(now - t_start, 0.001)
                if was_idle:
                    est = self.learner.get(st.id)
                    b = st.backend
                    decode_tps = est.decode_tps or b.seed_decode_tps or 50.0
                    # engine-scale prompt count: the engine report when
                    # available, else the chars/4 estimate scaled by the
                    # learned token_ratio. 0.6.5 unit fix: cached_tokens is
                    # ENGINE-scale - subtracting it from a raw chars/4
                    # estimate underflows the work to 0 whenever the
                    # tokenizer ratio exceeds ~1 (a live 92.7 s "cold
                    # load": the whole TTFT folded into the cold sample).
                    ratio = est.token_ratio if est.token_ratio > 0 else 1.0
                    ptok = prompt if prompt else job.input_tokens * ratio
                    # 0.5.0 (workstream C): the prefill WORK is the uncached
                    # remainder, not the full prompt - a wake-split priced on
                    # the full prompt over-estimates prefill time on cache
                    # hits, under-charges the wake side and feeds the rate
                    # EWMA a window that is mostly wake (the s2 under-
                    # learning). cached_tokens None = unreported = full work.
                    if cached_tokens is not None:
                        ptok = max(ptok - cached_tokens, 0)
                    # Depth-aware rate (fleet audit 2027-01-01): the bucket
                    # is keyed on the same engine-scale uncached work the
                    # estimate below prices with, so the wake split charges
                    # the prefill side at the rate this depth actually runs.
                    prefill_tps = (self.learner.prefill_tps_for(st.id, int(ptok))
                                   or b.seed_prefill_tps or 1500.0)
                    # 0.6.5: the estimate must predict the FULL prefill
                    # window (floor + work/rate) - the same decomposition
                    # the router prices with - or the learned floor leaks
                    # into every cold sample.
                    est_prefill = est.prefill_floor_s + ptok / max(prefill_tps, 1.0)
                    est_decode = completion / max(decode_tps, 1.0)
                    cold = max(total - est_prefill - est_decode, 0.0)
                    prefill_s = max(min(est_prefill, total - cold), 0.001)
                    decode_s = max(total - cold - prefill_s, 0.001)
                else:
                    cold = 0.0
                    prefill_s = 0.0
                    decode_s = total
            else:
                prefill_s = max((first_token_at or now) - t_start, 0.001)
                decode_s = max(now - (first_token_at or now), 0.001)
                cold = 0.0
                if was_idle and prefill_s > 0:
                    # crude separation of wake time from prefill work.
                    # 0.5.0 (workstream C): price the prefill side on the
                    # UNCACHED work (same fix as the non-stream path above) -
                    # the full prompt on a cache hit over-estimates prefill,
                    # hides the wake and drags the rate EWMA down.
                    # 0.6.5 unit fix: this path used the chars/4 estimate
                    # even when the engine REPORTED its prompt count, so
                    # cached_tokens (engine scale) subtracted from it
                    # underflowed the work to 0 whenever the tokenizer
                    # ratio exceeded ~1 - the whole TTFT then folded into
                    # cold_load_s (a live 92.7 s "cold load"). Use the
                    # engine-reported count when available, else scale the
                    # estimate by the learned ratio; predict the FULL
                    # prefill (floor + work/rate) so the learned floor does
                    # not leak into cold samples.
                    est = self.learner.get(st.id)
                    ratio = est.token_ratio if est.token_ratio > 0 else 1.0
                    work = prompt if prompt else job.input_tokens * ratio
                    if cached_tokens is not None:
                        work = max(work - cached_tokens, 0)
                    # Depth-aware rate (fleet audit 2027-01-01): same
                    # engine-scale uncached work keys the bucket this
                    # estimate prices with (fallback chain unchanged).
                    est_prefill = (est.prefill_floor_s
                                   + work / max(self.learner.prefill_tps_for(st.id, int(work))
                                                or 1500.0, 1.0))
                    cold = max(prefill_s - est_prefill, 0.0)
                    prefill_s -= cold
            # Token-ratio hint (storm fix 3): the engine-reported count is
            # the real tokenizer number, job.input_tokens the chars/4
            # estimate - the ratio is the correction the router prices
            # prefill with. Withheld when the engine reported nothing or
            # the estimate was too small to be a tokenizer signal (the
            # learner range-gates the value itself).
            ratio_hint = None
            if (prompt is not None and prompt > 0
                    and job.input_tokens >= MIN_RATIO_SAMPLE_TOKENS):
                ratio_hint = prompt / job.input_tokens
            self.learner.record_request(
                st.id,
                prompt_tokens=prompt or job.input_tokens,
                output_tokens=completion or 0,
                prefill_s=prefill_s,
                decode_s=decode_s,
                cold_load_s=cold if cold > 0 else None,
                seed_decode_tps=st.backend.seed_decode_tps,
                seed_prefill_tps=st.backend.seed_prefill_tps,
                seed_cold_load_s=st.backend.seed_cold_load_s,
                visible_tokens=visible,
                cached_tokens=cached_tokens,
                prompt_ratio=ratio_hint,
                # (0.8.3) attribute the wake sample to the model that was
                # actually loaded: residency-reporting engines name it, so
                # routing learns per-model cold priors. The scalar still
                # takes the sample (blended fallback + dashboard).
                cold_model=(st.client_models().get(job.model, job.model)
                            if st.residency_known and job.model else ""),
            )
            # Dashboard observation extras (0.6.0): router.finish() picks
            # these up off the handle for the terminal observation row -
            # token counts, the decode window and the cache report are only
            # known here, at the one point every success passes through.
            if job.handle is not None:
                job.handle.obs = {"tokens_out": completion or 0,
                                  "decode_s": round(decode_s, 3),
                                  "cached_tokens": cached_tokens}
        except Exception:  # noqa: BLE001 - learning must never break serving
            log.exception("learning failed")

    async def aclose(self) -> None:
        await self.client.aclose()


def _as_sse_bytes(line: str) -> bytes:
    if line.endswith(": keep-alive") or not line.strip():
        return line.encode() + b"\n\n"
    return line.encode() + b"\n\n"