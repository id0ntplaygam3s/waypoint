"""Fake OpenAI-compatible backend used by the test suite.

Simulates (per-instance, settable via levers):
  - decode speed (tok/s), prefill speed (tok/s), cold-load time
  - idle-unload timer (model unloads N s after last completion)
  - parallel slots (default 1, like the real boxes) with internal queue
  - streaming SSE + tool calls, cancellation when client disconnects
  - /health (non-waking: never loads the model, answers instantly)
  - /metrics with slot/queue telemetry like the real engines

Fault levers (for tests, via REST control API on the same port):
  POST /_lever {"offline": true}          -> stop answering entirely (black hole)
  POST /_lever {"stall": 30}              -> accept connections, never respond
  POST /_lever {"load": true|false}       -> force engine loaded/unloaded state
  POST /_lever {"state_override": "asleep"} -> force live.state verbatim
                                              (parked-engine tests, 0.8.17)
  POST /_lever {"sleep_status": 409}      -> /sleep + /unload refuse with
                                              this status code
  POST /_lever {"wake_status": 500}       -> /wake + /load refuse with
                                              this status code
  POST /_lever {"loading_s": 5}           -> simulate mid-load (props answer 503)
  POST /_lever {"unload_after": 12}       -> change idle-unload timer
  POST /_lever {"decode_tps": 40}         -> change simulated speed
  POST /_lever {"cold_load_s": 75}        -> change cold-load time
  POST /_lever {"reasoning_tokens": 40}   -> thinking model: emit 40
                                              reasoning_content deltas before
                                              content (Strata/qwen4 shape)
  POST /_lever {"reasoning_tps": 20}      -> reasoning delta rate (0=decode_tps)
  POST /_lever {"exhausted_by_reasoning": true}
                                          -> budget eaten by thinking: no
                                              content, finish=length
  POST /_lever {"usage_in_stream": true}  -> final stream chunk carries usage
  POST /_lever {"tool_tearing": true}     -> tool names/arguments arrive torn
                                              across chunks (some engines
                                              stream function calls this way)
  POST /_lever {"legacy_function_call": true}
                                          -> legacy delta.function_call shape,
                                              finish_reason "function_call"
  POST /_lever {"done_marker": true}      -> terminal "data: [DONE]" line
                                              (llama.cpp/vLLM convention)
  POST /_lever {"junk_lines": true}       -> malformed/incomplete SSE frames
                                              injected around the output
  POST /_lever {"no_usage_nonstream": true}
                                          -> non-stream responses omit usage
                                              (some engines/wrappers do)
  POST /_lever {"cached_tokens": 31}      -> usage reports 31 prompt-cache-
                                              hit tokens (usage.
                                              prompt_tokens_details.
                                              cached_tokens, clamped to the
                                              prompt size; Strata shape)
  POST /_lever {"prompt_report_factor": 1.8}
                                          -> usage.prompt_tokens scaled by
                                              this factor (structured prompts
                                              the real tokenizer counts above
                                              chars/4; feeds token-ratio
                                              learning)
  POST /_lever {"infinite_usage": true}   -> non-stream usage reports
                                              completion_tokens: Infinity
                                              (Python engines emit the bare
                                              Infinity literal)
  POST /_lever {"slow_s": 2}              -> stretch every non-stream
                                              completion by N seconds
                                              (mid-flight admin drills)
  POST /_lever {"slots": 2}               -> change parallelism
  POST /_lever {"fail_next": 2}           -> fail next N requests with 500
  POST /_lever {"noise": true}            -> stream heartbeats (SSE comment +
                                             empty-delta chunk) before content
  GET  /_state                            -> snapshot of simulated state

Cold-control routes (0.8.17 bench cold phase; the family paths at the
host root, gated like every other POST on the real engines):
  POST /sleep | /unload  -> force cold: loaded=False, the next request
                            pays cold_load_s through maybe_wake()
  POST /wake  | /load    -> restore warm: loaded=True
  Keyed engines answer 401 here without the Bearer key; every control
  call is recorded on the engine as control_calls [(path, body), ...].

Metadata endpoints (auto-discovery):
  Keyed engines (api_key set) answer 401 on /props and /v1/models without
  the Bearer key while /health stays open - the live fleet's exact
  behavior, so discovery-auth regressions fail here.
  /v1/models  always present; advertises the image modality only when the
              engine config says images=True (verified llama.cpp shape:
              data[].architecture.input_modalities + context_length).
  /props      llama.cpp family only (props_enabled): VERIFIED b13595 shape
              (total_slots, modalities.{vision,video,audio},
              default_generation_settings.n_ctx). Answers 503
              {"error":{"message":"Loading model"...}} while mid-load,
              exactly like a real llama.cpp server.

The point of the harness: router decisions can be tested deterministically
against known simulated hardware before touching real machines.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route


@dataclass
class SimConfig:
    decode_tps: float = 100.0
    prefill_tps: float = 2000.0
    cold_load_s: float = 0.0
    unload_after_s: float = 0.0        # 0 = never unload when idle
    slots: int = 1
    model: str = "fake-model"
    max_tokens: int = 4096
    start_loaded: bool = True
    # optional engine-reported facts (None = not reported on /health, so
    # tests can exercise waypoint's ingest vs config-fallback paths)
    images: bool | None = None
    idle_unload: float | None = None
    load_time_s: float | None = None
    # stock-llama.cpp-style /health: plain {"status": "ok"} with no
    # load-state keys at all (verified shape, llama.cpp b13595)
    bare_health: bool = False
    # auto-discovery metadata: /v1/models is always on; /props only when
    # props_enabled (llama.cpp family). n_ctx is the context window every
    # endpoint reports; props_vision/props_slots override the /props facts
    # (None = derive: vision from images, slots from cfg.slots).
    n_ctx: int = 131072
    props_enabled: bool = False
    props_vision: bool | None = None
    props_slots: int | None = None
    # keyed engine (real-fleet behavior, verified 2026-12): when set, the
    # metadata endpoints demand "Authorization: Bearer <api_key>" (401
    # otherwise) while /health stays open - exactly how the live engines
    # behave, so discovery-authentication regressions get caught here.
    api_key: str = ""


@dataclass
class InFlight:
    rid: str
    started: float
    prefill_s: float
    decode_s: float
    tokens: int
    first_token_at: float | None = None
    tokens_emitted: int = 0
    # /metrics current-job progress fields (0/None = not reported): the
    # prompt size and the client's raw max_tokens cap
    prompt_tokens: int = 0
    cap: int = 0


class FakeEngine:
    """One simulated engine instance."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.loaded = cfg.start_loaded
        self.loading_until: float | None = None
        self.last_activity: float = time.time()
        self.inflight: dict[str, InFlight] = {}
        self.queue: list[tuple[float, dict]] = []       # (arrival, request body)
        self.requests_served = 0
        self.requests_failed = 0
        self.load_count = 0
        self.health_hits = 0            # /health probe counter (pacing tests)
        # rolling window of COMPLETED jobs, Strata /metrics shape (verified
        # live): last ~12, each with duration_s. /metrics serves it newest
        # first; the occupancy poller prices invisible work with the median.
        self.recent: deque = deque(maxlen=12)
        # levers
        self.offline = False
        self.stall = False
        self.fail_next = 0
        self.mid_stream_fail_after: int | None = None   # N chunks then abort
        self.cut_connection = False              # with mid_stream_fail_after:
                                                 # drop the connection, not EOF
        self.noise = False                    # emit heartbeats before content
        # verbatim live.state override (0.8.17 asleep tests): the engine's
        # own word replaces the computed state. Basalt reports "asleep"
        # while parked (loaded, VRAM free, wakes on request) - the fake
        # needs to say it too.
        self.state_override: str | None = None
        # cold-control levers (0.8.17 bench cold phase): forced status for
        # the family control routes, plus a record of every control call
        # (path, body) served, in order.
        self.sleep_status = 200          # /sleep + /unload refusal code
        self.wake_status = 200           # /wake + /load refusal code
        self.control_calls: list = []
        # thinking-model levers (standard OpenAI-compatible wire shapes;
        # the default mimics the DeepSeek/vLLM/SGLang reasoning_content
        # convention verified in production): N reasoning deltas before any
        # content at reasoning_tps (0 = decode_tps); reasoning_field picks
        # the delta field name ("reasoning_content" or "reasoning");
        # reasoning_interleave alternates one reasoning delta per content
        # delta instead of thinking first; exhausted_by_reasoning = budget
        # eaten by thinking (no content, finish=length); usage_in_stream =
        # engine sends a usage object in the final stream chunk.
        self.reasoning_tokens = 0
        self.reasoning_tps = 0.0
        self.reasoning_field = "reasoning_content"
        self.reasoning_interleave = False
        self.exhausted_by_reasoning = False
        self.usage_in_stream = False
        # protocol-shape levers (compatibility matrix work):
        self.tool_tearing = False
        self.legacy_function_call = False
        self.done_marker = False
        self.junk_lines = False
        self.no_usage_nonstream = False
        # prompt-cache reporting (Strata 0.1.79 wire shape): N prompt tokens
        # served from the engine's prefix cache, reported in usage
        self.cached_tokens = 0
        # tokenizer-count reporting: usage.prompt_tokens scaled by this factor
        # (default 1.0 = same chars/4 the proxy estimates with). >1 emulates
        # structured prompts (JSON tools/args) where the real tokenizer counts
        # more than chars/4 - the undercount the token-ratio learner fixes.
        self.prompt_report_factor = 1.0
        # misconfigured-base_url emulation: chat answers with this 3xx +
        # redirect body instead of a completion (audit F6)
        self.redirect_status = 0
        # buggy-engine emulation: usage.completion_tokens = Infinity, the
        # bare JSON literal Python's json.dumps writes for float("inf")
        self.infinite_usage = False
        # GPU temperature for /metrics' hardware.gpu_temp (thermal guard
        # tests, 0.4.5). None = the key is absent entirely, like a stock
        # llama.cpp export the guard must simply not see a temperature in.
        self.gpu_temp = None
        # Per-GPU array for /metrics' hardware.gpus (Strata 0.2.x and Basalt
        # shape; hardware facts tests, 0.6.9): list of dicts carrying
        # index/temp/util/mem_used/mem_total/power/pcie_*. Empty = key
        # absent. Per-card PCIe fields ride through raw (0.8.13).
        self.gpus: list = []
        # CPU utilization % and host RAM bytes for /metrics' hardware.cpu /
        # ram_used / ram_total (hardware facts tests, 0.6.9). None = absent.
        self.cpu = None
        self.ram_used = None
        self.ram_total = None
        # Flat GPU utilization % for /metrics' hardware.gpu_util (0.8.14):
        # the flat-shape counterpart of gpus[].util - thermal.py prefers
        # per-card values and falls back to this scalar. None = absent.
        self.gpu_util = None
        # Flat-shape PCIe link levers (0.8.13): dict with any of
        # gen_max/width/rx_mb/tx_mb -> emitted as hardware.gpu_pcie_*
        # (older Strata builds' flat shape). None = keys absent.
        self.pcie = None
        # stretch non-stream completions (mid-flight admin drills)
        self.slow_s = 0.0
        self.requests_started = 0
        self._lock = asyncio.Lock()
        self._unload_task: asyncio.Task | None = None

    # ---------- health (NON-WAKING: never touches loaded state) ----------
    def health(self) -> dict:
        if self.offline:
            raise ConnectionError("offline")
        if self.cfg.bare_health:
            # stock llama.cpp shape: no load-state keys, ever
            return {"status": "ok"}
        loading = self.loading_until is not None and time.time() < self.loading_until
        h = {
            "status": "ok",
            "model": self.cfg.model,
            "loaded": self.loaded and not loading,
            "loading": loading,
            "service": "fake",
            "max_context": self.cfg.n_ctx,
        }
        if self.cfg.images is not None:
            h["images"] = self.cfg.images
        if self.cfg.idle_unload is not None:
            h["idle_unload"] = self.cfg.idle_unload
        if self.cfg.load_time_s is not None:
            h["load_time_s"] = self.cfg.load_time_s
        if self.cfg.unload_after_s > 0:
            h["unload_after_s"] = self.cfg.unload_after_s
        return h

    async def health_async(self) -> dict:
        self.health_hits += 1
        if self.stall:
            await asyncio.sleep(3600)   # black hole: accept, never answer
        return self.health()

    # ---------- simulated inference ----------
    def _estimate(self, body: dict) -> tuple[float, float, int]:
        """(prefill_s, decode_s, out_tokens) from body + current config."""
        prompt_tokens = _count_prompt_tokens(body)
        prefill_s = prompt_tokens / max(self.cfg.prefill_tps, 1.0)
        out_tokens = _requested_output(body)
        decode_s = out_tokens / max(self.cfg.decode_tps, 1.0)
        return prefill_s, decode_s, out_tokens

    async def maybe_wake(self) -> float:
        """If model is unloaded, simulate cold load. Returns seconds spent loading."""
        if self.loaded or self.loading_until is not None:
            return 0.0
        if self.cfg.cold_load_s <= 0:
            self.loaded = True
            return 0.0
        self.load_count += 1
        self.loading_until = time.time() + self.cfg.cold_load_s
        await asyncio.sleep(self.cfg.cold_load_s)
        self.loading_until = None
        self.loaded = True
        return self.cfg.cold_load_s

    async def handle_chat(self, body: dict) -> Response:
        if self.offline:
            raise ConnectionError("offline")
        if self.stall:
            # truly black-holed: never respond, and do NOT release the lock
            await asyncio.sleep(3600)
        if self.redirect_status:
            # a base_url typo pointing at a redirecting endpoint: the answer
            # is an HTML redirect page, never a completion
            self.requests_failed += 1
            return Response(status_code=self.redirect_status,
                            headers={"Location": "https://example.invalid/moved"},
                            media_type="text/html",
                            content=b"<html><body>Moved</body></html>")
        if self.fail_next > 0:
            self.fail_next -= 1
            self.requests_failed += 1
            return JSONResponse({"error": {"message": "simulated failure", "type": "server_error"}}, status_code=500)
        self.requests_started += 1

        wake_s = await self.maybe_wake()
        prefill_s, decode_s, out_tokens = self._estimate(body)

        rid = f"r_{uuid.uuid4().hex[:8]}"
        cap = body.get("max_tokens") or body.get("max_completion_tokens") or 0
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 0:
            cap = 0
        fin = InFlight(rid=rid, started=time.time(), prefill_s=prefill_s,
                       decode_s=decode_s, tokens=out_tokens,
                       prompt_tokens=_count_prompt_tokens(body), cap=cap)
        async with self._lock:
            self.inflight[rid] = fin
        try:
            if body.get("stream"):
                # streaming: inflight bookkeeping is released by the generator
                # itself (finally), so it stays visible while generating
                return await self._stream(fin, body, prefill_s, decode_s)
            r_tps = self.reasoning_tps if self.reasoning_tps > 0 else self.cfg.decode_tps
            r_s = (self.reasoning_tokens / max(r_tps, 0.001)
                   if self.reasoning_tokens else 0.0)
            content_tokens = 0 if (self.reasoning_tokens
                                   and self.exhausted_by_reasoning) else fin.tokens
            await asyncio.sleep(prefill_s + decode_s + r_s + self.slow_s)
            self._complete(fin)
            resp = _chat_completion(
                body, content_tokens, reasoning=self.reasoning_tokens,
                exhausted=self.exhausted_by_reasoning,
                cached=self.cached_tokens,
                factor=self.prompt_report_factor)
            if self.infinite_usage:
                # json.dumps writes the bare Infinity literal (allow_nan
                # default) - exactly what a Python engine bug emits
                resp["usage"]["completion_tokens"] = float("inf")
            if self.no_usage_nonstream:
                # engines that omit usage on non-stream responses
                resp.pop("usage", None)
            if self.infinite_usage:
                # Starlette's JSONResponse serialises with allow_nan=False;
                # the bug being simulated emits the literal, so serialise
                # this body by hand with the default (allow_nan=True)
                return Response(content=json.dumps(resp).encode(),
                                media_type="application/json")
            return JSONResponse(resp)
        finally:
            if not body.get("stream"):
                async with self._lock:
                    self.inflight.pop(rid, None)

    async def _stream(self, fin: InFlight, body: dict, prefill_s: float,
                      decode_s: float) -> StreamingResponse:
        async def gen():
            chunk_id = f"chatcmpl-{fin.rid}"
            # Everything from the first heartbeat through the last token is
            # inside the try below: a client disconnect can land at ANY await
            # point - during prefill (before the first token) or mid-decode.
            # Wherever it lands, the CancelledError handler counts the
            # partial and the finally releases the inflight entry. (With the
            # prefill sleep outside the try, a disconnect during prefill used
            # to leak the entry silently - generation stopped but the
            # accounting never caught up.)
            try:
                if self.noise:
                    # heartbeats real engines send before (and between) tokens:
                    # an SSE comment line + an empty-delta chunk. Not output.
                    yield ": keep-alive\n\n"
                    await asyncio.sleep(0.01)
                    yield _sse(chunk_id, {}, finish=None)
                    await asyncio.sleep(0.01)
                if self.junk_lines:
                    # malformed frames a buggy engine might emit before output:
                    # broken JSON and an unknown-shape payload. Not generation.
                    yield "data: {not json\n\n"
                    yield 'data: {"weird": [1, 2, 3]}\n\n'
                # cold load was already slept in maybe_wake() before the response
                # started — counting wake_s again here would double-charge it and
                # blow the router's TTFT window (load_wait + prefill, counted once)
                await asyncio.sleep(max(prefill_s, 0.001))
                fin.first_token_at = time.time()
                role = "assistant"
                tool_calls = _tool_call_plan(body, fin.tokens)
                text = "lorem ipsum " * fin.tokens
                words = text.split(" ")
                per_tok = decode_s / max(fin.tokens, 1)
                per_r = 1.0 / max(self.reasoning_tps if self.reasoning_tps > 0
                                  else self.cfg.decode_tps, 0.001)
                if self.reasoning_tokens > 0 and not self.reasoning_interleave:
                    # thinking model: reasoning deltas BEFORE any content
                    # (field name per the reasoning_field lever)
                    for i in range(self.reasoning_tokens):
                        delta = {self.reasoning_field: f"think{i} "}
                        if i == 0:
                            delta["role"] = role
                        fin.tokens_emitted += 1
                        yield _sse(chunk_id, delta)
                        await asyncio.sleep(per_r)
                    fin.tokens_emitted += 1
                    if self.exhausted_by_reasoning:
                        # budget eaten by thinking: no content, finish=length
                        yield _sse(chunk_id, {}, finish="length")
                        if self.usage_in_stream:
                            yield _usage_sse(chunk_id, body, self.reasoning_tokens,
                                             0, cached=self.cached_tokens,
                                             factor=self.prompt_report_factor)
                        if self.junk_lines:
                            yield 'data: {"truncated": true\n\n'
                        if self.done_marker:
                            yield "data: [DONE]\n\n"
                        self._complete(fin)
                        return
                if tool_calls is not None and self.legacy_function_call:
                    # legacy OpenAI shape: delta.function_call fragments,
                    # terminal finish_reason "function_call" (single call)
                    name, args = tool_calls[0]
                    fin.tokens_emitted += 1
                    yield _sse(chunk_id,
                               {"function_call": {"name": name, "arguments": ""}},
                               role=role)
                    await asyncio.sleep(per_tok)
                    for k in range(0, len(args), 6):
                        fin.tokens_emitted += 1
                        yield _sse(chunk_id,
                                   {"function_call": {"arguments": args[k:k + 6]}})
                        await asyncio.sleep(per_tok)
                    yield _sse(chunk_id, {}, finish="function_call")
                elif tool_calls is not None:
                    # stream tool-call deltas (mimic OpenAI shape); with
                    # tool_tearing the name and arguments arrive torn across
                    # chunks - some engines stream function calls this way
                    for i, (name, args) in enumerate(tool_calls):
                        if self.tool_tearing:
                            name_parts = [name[:3], name[3:6], name[6:]]
                            arg_parts = [args[k:k + 4]
                                         for k in range(0, len(args), 4)]
                        else:
                            name_parts, arg_parts = [name], [args]
                        fin.tokens_emitted += 1
                        yield _sse(chunk_id, {"tool_calls": [{
                            "index": i, "id": f"call_{fin.rid}_{i}",
                            "type": "function",
                            "function": {"name": name_parts[0], "arguments": ""}}]},
                            role=role)
                        await asyncio.sleep(per_tok)
                        for frag in name_parts[1:]:
                            fin.tokens_emitted += 1
                            yield _sse(chunk_id, {"tool_calls": [
                                {"index": i, "function": {"name": frag}}]})
                            await asyncio.sleep(per_tok)
                        for frag in arg_parts:
                            fin.tokens_emitted += 1
                            yield _sse(chunk_id, {"tool_calls": [
                                {"index": i, "function": {"arguments": frag}}]})
                            await asyncio.sleep(per_tok)
                    yield _sse(chunk_id, {}, finish="tool_calls")
                else:
                    first = True
                    r_done = 0
                    for w in words:
                        if (self.mid_stream_fail_after is not None
                                and fin.tokens_emitted >= self.mid_stream_fail_after):
                            # abort mid-stream: close without finish reason
                            # (cut_connection: drop the TCP connection instead
                            # of a clean early EOF, so the client sees a
                            # transport error, not a short stream)
                            raise _StreamCut() if self.cut_connection else _StreamAbort()
                        if (self.reasoning_interleave
                                and r_done < self.reasoning_tokens):
                            # interleaved thinking: one reasoning delta
                            # between content deltas
                            delta_r = {self.reasoning_field: f"think{r_done} "}
                            r_done += 1
                            fin.tokens_emitted += 1
                            yield _sse(chunk_id, delta_r)
                            await asyncio.sleep(per_r)
                        delta = {"content": w + (" " if not first else "")}
                        if first:
                            delta["role"] = role
                            first = False
                        fin.tokens_emitted += 1
                        yield _sse(chunk_id, delta)
                        if self.junk_lines and fin.tokens_emitted % 10 == 0:
                            # null-content delta mid-stream: valid frame,
                            # not generation - some engines send these
                            yield ('data: {"choices": [{"delta": '
                                   '{"content": null}}]}\n\n')
                        await asyncio.sleep(per_tok)
                    yield _sse(chunk_id, {}, finish="stop")
                if self.usage_in_stream:
                    # engines that report usage in-stream send it as a final
                    # chunk with empty choices (OpenAI shape)
                    yield _usage_sse(chunk_id, body, self.reasoning_tokens,
                                     fin.tokens, cached=self.cached_tokens,
                                     factor=self.prompt_report_factor)
                if self.junk_lines:
                    # an incomplete frame right before the terminator
                    yield 'data: {"truncated": true\n\n'
                if self.done_marker:
                    yield "data: [DONE]\n\n"
                self._complete(fin)
            except asyncio.CancelledError:
                # client disconnected (mid-prefill or mid-stream): stop
                # generating, record the partial request
                self.requests_served += 1
                raise
            except _StreamAbort:
                self.requests_failed += 1
            finally:
                async with self._lock:
                    self.inflight.pop(fin.rid, None)
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"cache-control": "no-cache", "x-accel-buffering": "no"})

    def _complete(self, fin: InFlight) -> None:
        self.requests_served += 1
        self.last_activity = time.time()
        self.recent.append({"id": fin.rid, "time": self.last_activity,
                            "duration_s": round(self.last_activity - fin.started, 3),
                            "finish": "stop", "output_tokens": fin.tokens})
        self._schedule_unload()

    def _schedule_unload(self) -> None:
        if self._unload_task is not None:
            self._unload_task.cancel()
        if self.cfg.unload_after_s > 0:
            self._unload_task = asyncio.create_task(self._unload_later())

    async def _unload_later(self) -> None:
        try:
            await asyncio.sleep(self.cfg.unload_after_s)
            async with self._lock:
                if not self.inflight and time.time() - self.last_activity >= self.cfg.unload_after_s - 0.5:
                    self.loaded = False
        except asyncio.CancelledError:
            pass

    # ---------- metrics ----------
    def metrics(self) -> dict:
        loading = self.loading_until is not None and time.time() < self.loading_until
        m = {
            "engine": {"model": self.cfg.model, "version": "fake",
                       "max_context": self.cfg.n_ctx},
            "live": {
                "state": self.state_override or ("generating" if self.inflight else ("loading" if loading else ("idle" if self.loaded else "unloaded"))),
                "queued": len(self.queue),
                "slots": {"total": self.cfg.slots, "active": len(self.inflight), "queue_depth": len(self.queue)},
                "tok_s": self.cfg.decode_tps,
            },
            "requests_served": self.requests_served,
            "requests_failed": self.requests_failed,
            "load_count": self.load_count,
        }
        # Strata shape: last ~12 COMPLETED jobs, newest first (the live
        # engines replace entries on completion; the fake only appends)
        m["requests"] = list(reversed(self.recent))
        # current-job progress fields (Strata shape while a job runs): the
        # OLDEST inflight job represents the box. The gateway's parser
        # omits absent/null fields, so leaving the keys out when idle is
        # safe - and matches the real engines' idle nulls.
        job = min(self.inflight.values(), key=lambda f: f.started,
                  default=None)
        if job is not None:
            m["live"].update({
                "phase": ("reading the prompt"
                          if job.first_token_at is None else "generating"),
                "prompt_tokens": job.prompt_tokens,
                "prompt_read": job.prompt_tokens,
                "prompt_total": job.prompt_tokens,
                # token-scale progress: tokens_emitted counts SSE chunks
                # and the fake streams one per WORD (2x per nominal token),
                # so bound it by the token estimate - real engines report
                # generated <= max_tokens, the strip must see the same
                "generated": min(job.tokens_emitted, job.tokens),
                "elapsed_s": round(time.time() - job.started, 1),
            })
            if job.cap > 0:
                m["live"]["max_tokens"] = job.cap
            # KV-cache occupancy (Basalt shape, live-verified 2026-12-31):
            # the job's prompt + generated tokens against the engine's
            # context capacity. The fake streams one SSE chunk per word,
            # so generated tracks tokens_emitted - same bound as above.
            m["live"]["kv"] = {
                "used_tokens": job.prompt_tokens
                    + min(job.tokens_emitted, job.tokens),
                "capacity_tokens": self.cfg.n_ctx,
            }
        # Nested hardware block, only when a lever is set (None/empty keeps
        # the keys absent - the guard's "no reading"). gpu_temp = flat scalar
        # shape (Strata 0.1.x); gpus = per-card array shape (Strata 0.2.x /
        # Basalt). Both can coexist: real 0.2.x emits the array plus flat
        # summaries, and the parser must prefer per-card values. cpu /
        # ram_used / ram_total ride along when leved (hardware facts, 0.6.9);
        # the pcie dict emits the flat gpu_pcie_* keys (0.8.13).
        hw = {}
        if self.gpu_temp is not None:
            hw["gpu_temp"] = self.gpu_temp
        if self.gpus:
            hw["gpus"] = self.gpus
        if self.gpu_util is not None:
            hw["gpu_util"] = self.gpu_util
        if self.cpu is not None:
            hw["cpu"] = self.cpu
        if self.ram_used is not None:
            hw["ram_used"] = self.ram_used
        if self.ram_total is not None:
            hw["ram_total"] = self.ram_total
        if self.pcie:
            for k in ("gen_max", "width", "rx_mb", "tx_mb"):
                v = self.pcie.get(k)
                if v is not None:
                    hw[f"gpu_pcie_{k}"] = v
        if hw:
            m["hardware"] = hw
        return m


def _count_prompt_tokens(body: dict) -> int:
    msgs = body.get("messages", [])
    chars = sum(len(m.get("content") or "") if isinstance(m.get("content"), str)
                else sum(len(p.get("text", "")) for p in m.get("content", []) if isinstance(p, dict))
                for m in msgs)
    return max(chars // 4, 1)


def _requested_output(body: dict) -> int:
    mt = body.get("max_tokens") or body.get("max_completion_tokens")
    if mt:
        return min(int(mt), 512)   # fake streams are small; cap for test speed
    return 32


def _tool_call_plan(body: dict, n_tokens: int):
    """If the request forces a tool call (marker in last message), emit one
    (%%TOOL%%) or two parallel calls (%%TOOLS2%%)."""
    msgs = body.get("messages", [])
    if msgs and isinstance(msgs[-1].get("content"), str):
        marker = msgs[-1]["content"]
        if "%%TOOLS2%%" in marker:
            return [("get_weather", '{"city": "London"}'),
                    ("get_time", '{"tz": "UTC"}')]
        if "%%TOOL%%" in marker:
            return [("get_weather", '{"city": "London"}')]
    return None


def _sse(chunk_id: str, delta: dict, role: str | None = None, finish: str | None = None) -> str:
    payload = {"id": chunk_id, "object": "chat.completion.chunk",
               "created": int(time.time()), "model": "fake-model",
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(payload)}\n\n"


def _usage_sse(chunk_id: str, body: dict, reasoning_tokens: int,
               content_tokens: int, cached: int = 0, factor: float = 1.0) -> str:
    """Final in-stream usage chunk (OpenAI shape: empty choices + usage).
    completion_tokens counts ALL generated tokens, reasoning included."""
    ptok = max(int(_count_prompt_tokens(body) * factor), 1)
    total = reasoning_tokens + content_tokens
    usage = {"prompt_tokens": ptok, "completion_tokens": total,
             "total_tokens": ptok + total}
    if reasoning_tokens:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    if cached > 0:
        usage["prompt_tokens_details"] = {
            "cached_tokens": min(cached, ptok)}
    payload = {"id": chunk_id, "object": "chat.completion.chunk",
               "created": int(time.time()), "model": "fake-model",
               "choices": [], "usage": usage}
    return f"data: {json.dumps(payload)}\n\n"


class _StreamAbort(Exception):
    """Internal: simulate upstream dying mid-stream."""


class _StreamCut(Exception):
    """Internal: like _StreamAbort but UNCAUGHT - the generator dies and
    uvicorn drops the connection, so the client sees a transport error."""


def _chat_completion(body: dict, tokens: int, reasoning: int = 0,
                     exhausted: bool = False, cached: int = 0,
                     factor: float = 1.0) -> dict:
    ptok = max(int(_count_prompt_tokens(body) * factor), 1)
    completion = tokens + reasoning
    usage = {"prompt_tokens": ptok, "completion_tokens": completion,
             "total_tokens": ptok + completion}
    if reasoning:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    if cached > 0:
        usage["prompt_tokens_details"] = {
            "cached_tokens": min(cached, ptok)}
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}", "object": "chat.completion",
        "created": int(time.time()), "model": body.get("model", "fake-model"),
        "choices": [{"index": 0,
                     "message": {"role": "assistant",
                                 "content": "" if exhausted else "lorem ipsum " * tokens},
                     "finish_reason": "length" if exhausted else "stop"}],
        "usage": usage,
    }


def build_app(cfg: SimConfig, engine: FakeEngine | None = None) -> Starlette:
    eng = engine or FakeEngine(cfg)

    async def health(_req):
        try:
            return JSONResponse(await eng.health_async())
        except ConnectionError:
            return Response(status_code=503)

    def _keyed_unauthorized(req) -> bool:
        # keyed engines guard the metadata endpoints (not /health)
        return bool(cfg.api_key) and \
            req.headers.get("authorization") != "Bearer " + cfg.api_key

    async def models(_req):
        if _keyed_unauthorized(_req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        # verified b13595 behavior: mid-load, /v1/models answers 503 too
        if eng.loading_until is not None and time.time() < eng.loading_until:
            return JSONResponse({"error": {"message": "Loading model"}},
                                status_code=503)
        return JSONResponse({"object": "list", "data": [
            {"id": cfg.model, "object": "model", "owned_by": "fake",
             "architecture": {"input_modalities":
                                  ["text", "image"] if cfg.images else ["text"],
                              "output_modalities": ["text"]},
             "context_length": cfg.n_ctx}]})

    async def props(_req):
        if _keyed_unauthorized(_req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        # llama.cpp family only; verified b13595 mid-load behavior: 503 with
        # {"error":{"message":"Loading model",...}} - discovery must skip it
        if not cfg.props_enabled:
            return JSONResponse({"error": "not found"}, status_code=404)
        if eng.loading_until is not None and time.time() < eng.loading_until:
            return JSONResponse({"error": {"message": "Loading model"}},
                                status_code=503)
        return JSONResponse({
            "total_slots": cfg.props_slots if cfg.props_slots is not None else cfg.slots,
            "modalities": {"vision": bool(cfg.props_vision if cfg.props_vision
                                          is not None else cfg.images),
                           "video": False, "audio": False},
            "default_generation_settings": {"n_ctx": cfg.n_ctx},
        })

    async def chat(req):
        body = await req.json()
        return await eng.handle_chat(body)

    async def metrics(_req):
        return JSONResponse(eng.metrics())

    async def cold_force(req):
        # family control route (/sleep, /unload): record the call, honour
        # a forced refusal, then mark the engine cold - the next request
        # pays cfg.cold_load_s through maybe_wake()
        if _keyed_unauthorized(req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        body = await req.json()
        eng.control_calls.append((req.scope["path"], body))
        if eng.sleep_status != 200:
            return JSONResponse({"error": "simulated control refusal"},
                                status_code=eng.sleep_status)
        eng.loaded = False
        return JSONResponse({"ok": True})

    async def cold_restore(req):
        # family control route (/wake, /load): courtesy restore - a
        # refusal is simulated with wake_status, never raised
        if _keyed_unauthorized(req):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        body = await req.json()
        eng.control_calls.append((req.scope["path"], body))
        if eng.wake_status != 200:
            return JSONResponse({"error": "simulated wake failure"},
                                status_code=eng.wake_status)
        eng.loaded = True
        return JSONResponse({"ok": True})

    async def lever(req):
        patch = await req.json()
        for k, v in patch.items():
            if hasattr(eng, k):
                setattr(eng, k, v)
            elif k == "slots":
                eng.cfg.slots = int(v)
            elif k == "decode_tps":
                eng.cfg.decode_tps = float(v)
            elif k == "cold_load_s":
                eng.cfg.cold_load_s = float(v)
            elif k == "unload_after":
                eng.cfg.unload_after_s = float(v)
                eng._schedule_unload()
            elif k == "load":
                if eng._unload_task is not None:
                    eng._unload_task.cancel()
                eng.loaded = bool(v)
            elif k == "loading_s":
                # simulate mid-load: metadata endpoints answer 503 like a
                # real llama.cpp server; seconds of simulated load time
                eng.loading_until = time.time() + float(v)
            else:
                return JSONResponse({"error": f"unknown lever {k}"}, status_code=400)
        return JSONResponse({"ok": True})

    async def state(_req):
        return JSONResponse({
            "loaded": eng.loaded, "loading": eng.loading_until is not None,
            "offline": eng.offline, "inflight": len(eng.inflight),
            "served": eng.requests_served, "failed": eng.requests_failed,
            "load_count": eng.load_count, "health_hits": eng.health_hits,
            "cfg": {"decode_tps": eng.cfg.decode_tps, "cold_load_s": eng.cfg.cold_load_s,
                    "unload_after_s": eng.cfg.unload_after_s, "slots": eng.cfg.slots},
        })

    routes = [
        Route("/health", health), Route("/v1/models", models),
        Route("/props", props),
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/metrics", metrics), Route("/_lever", lever, methods=["POST"]),
        Route("/_state", state),
        # family cold-control routes (0.8.17 bench cold phase)
        Route("/sleep", cold_force, methods=["POST"]),
        Route("/wake", cold_restore, methods=["POST"]),
        Route("/unload", cold_force, methods=["POST"]),
        Route("/load", cold_restore, methods=["POST"]),
    ]
    return Starlette(routes=routes)


def make_engine(decode_tps: float = 100.0, cold_load_s: float = 0.0,
                unload_after_s: float = 0.0, slots: int = 1,
                model: str = "fake-model", start_loaded: bool = True,
                prefill_tps: float = 2000.0,
                images: bool | None = None, idle_unload: float | None = None,
                load_time_s: float | None = None,
                bare_health: bool = False,
                n_ctx: int = 131072, props_enabled: bool = False,
                props_vision: bool | None = None,
                props_slots: int | None = None,
                api_key: str = "") -> tuple[FakeEngine, SimConfig]:
    cfg = SimConfig(decode_tps=decode_tps, cold_load_s=cold_load_s,
                    unload_after_s=unload_after_s, slots=slots, model=model,
                    start_loaded=start_loaded, prefill_tps=prefill_tps,
                    images=images, idle_unload=idle_unload,
                    load_time_s=load_time_s, bare_health=bare_health,
                    n_ctx=n_ctx, props_enabled=props_enabled,
                    props_vision=props_vision, props_slots=props_slots,
                    api_key=api_key)
    return FakeEngine(cfg), cfg