"""Seed benchmark (0.8.11): measure a backend's raw decode/prefill speed
and write it into the config seeds - an initialisation pass that ignores
learned data.

The three seed fields (seed_decode_tps / seed_prefill_tps /
seed_cold_load_s) are priors: the learner overrides them within a few real
requests. Before any traffic has been seen they are the router's only
speed estimate, and guessing them by hand is error-prone. This module
measures them instead:

  1. settle   - the backend is disabled (out of routing) and the gateway's
                in-flight requests for it are drained, so the measurement
                sees an idle engine.
  2. decode   - one streaming completion with a fixed prompt; tokens/sec
                = generated tokens over the first-to-last generation chunk
                window (usage.completion_tokens when the engine reports it,
                generation-chunk count otherwise).
  3. prefill  - two streaming completions with max_tokens=1 at two prompt
                sizes; prompt-processing tokens/sec = the slope of
                (prompt tokens) / (time to first generation chunk) between
                the two sizes, which cancels the constant request overhead.
  4. write    - the measured values go through set_manual() and are saved
                to the config file; the backend's previous enabled state is
                restored. seed_cold_load_s is NOT measured: the OpenAI API
                surface cannot force an engine unload, so a cold-load number
                would be a guess. It is left untouched.

Measurements are raw engine responses - the learner is never consulted or
written. One benchmark runs at a time across the whole gateway.
"""
import asyncio
import logging
import time

import httpx

from wp.proxy import _sse_line_info

log = logging.getLogger(__name__)

# --- tuning constants (not config keys: this is an on-demand admin tool) ---
SETTLE_CAP_S = 45.0        # max wait for the gateway to drain in-flight work
SETTLE_POLL_S = 0.5
GRACE_S = 0.3              # beat after the drain before measuring
DECODE_TOKENS = 64         # output tokens for the decode measurement
GEN_WINDOW_MIN_S = 0.05    # below this the decode window is noise, not speed
SLOPE_WINDOW_MIN_S = 0.05  # below this the two prefill TTFTs are indistinguishable
REQUEST_TIMEOUT_S = 90.0   # per measurement request (connect included)

# Fixed prompts. The large one is ~2100 tokens (chars/4) so the prefill
# slope has a long lever; sizes are chosen, not measured, because the
# slope uses the engine's own prompt_tokens (or the same chars/4 estimate
# the rest of waypoint uses) on both ends.
_SENTENCE = ("The quick brown fox jumps over the lazy dog while the pair "
             "builds software together. ")
DECODE_PROMPT = ("Count from one to twenty, one number per line. "
                 "Do not add any other text.")
PREFILL_SMALL = _SENTENCE * 2          # ~43 tokens
PREFILL_LARGE = _SENTENCE * 100        # ~2150 tokens


def _est_tokens(text: str) -> int:
    """The chars/4 heuristic every other waypoint token estimate uses."""
    return max(len(text) // 4, 1)


class SeedBench:
    """Holds one run at a time. Constructed by the App with the live
    config/states/events and a save callback (App._save_config)."""

    def __init__(self, config, states, events, save):
        self.config = config
        self.states = states
        self.events = events
        self._save = save
        self._task: asyncio.Task | None = None
        self._bid = ""
        self._status: dict = self._idle()

    # ---------- public surface ----------

    @staticmethod
    def _idle() -> dict:
        return {"state": "idle", "detail": "", "decode_tps": None,
                "prefill_tps": None, "started_at": None, "finished_at": None}

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def status(self, bid: str) -> dict:
        """Status of the run for `bid`: live while it runs, and kept after
        it finishes (the dashboard polls for the final result). Any other
        backend reads idle."""
        if self._task is not None and self._bid == bid:
            return dict(self._status)
        return self._idle()

    def start(self, bid: str) -> bool:
        """Begin a run. False when one is already in flight."""
        if self.running:
            return False
        self._bid = bid
        self._status = {"state": "settling",
                        "detail": "backend disabled; draining in-flight requests",
                        "decode_tps": None, "prefill_tps": None,
                        "started_at": time.time(), "finished_at": None}
        self._task = asyncio.create_task(self._run(bid))
        return True

    def cancel(self) -> None:
        """Fire-and-forget cancel (see shutdown() for the awaited form)."""
        if self.running:
            self._task.cancel()

    async def shutdown(self) -> None:
        """App shutdown: stop the run and let its finally restore the
        backend's enabled flag. No seeds are written."""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    # ---------- the run ----------

    async def _run(self, bid: str) -> None:
        st = self.states.get(bid)
        if st is None:
            self._finish_error(bid, "backend vanished before the benchmark started")
            return
        b = st.backend
        prior_enabled = b.enabled
        # Out of routing for the whole measurement: the prober and the
        # occupancy monitor both skip disabled backends, and the router
        # never dispatches to one. Direct assignment (not set_manual):
        # `enabled` is not an auto field, and the prior value must not be
        # re-pinned as an edit.
        b.enabled = False
        decode_tps = None
        prefill_tps = None
        detail = ""
        try:
            await self._settle(st)
            if self.states.get(bid) is None:
                self._finish_error(bid, "backend deleted during the benchmark")
                return
            self._phase("decoding", f"measuring decode speed ({DECODE_TOKENS} tokens)")
            decode_tps = await self._measure_decode(st, b)
            if self.states.get(bid) is None:
                self._finish_error(bid, "backend deleted during the benchmark")
                return
            self._phase("measuring_prefill", "measuring prompt-processing speed")
            try:
                prefill_tps = await self._measure_prefill(st, b)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - a broken prefill probe
                # must not throw away the decode measurement that already
                # succeeded: report the partial result instead
                prefill_tps = None
                why = f"{type(e).__name__}: {e}"
                detail = ("decode measured; prefill probe failed ("
                          + why[:120] + ")")
            if prefill_tps is None and not detail:
                detail = "decode measured; prefill unmeasurable (window too small)"
            # restore BEFORE writing: the saved config file must not carry
            # the benchmark's temporary disable (the finally re-restores -
            # idempotent - for the error paths)
            b.enabled = prior_enabled
            # write what was measured
            if decode_tps is not None:
                b.set_manual("seed_decode_tps", round(decode_tps, 1))
            if prefill_tps is not None:
                b.set_manual("seed_prefill_tps", round(prefill_tps))
            self._save()
            text = (f"seed benchmark: decode {decode_tps:.1f} tok/s"
                    if decode_tps is not None else "seed benchmark: no speeds measured")
            if prefill_tps is not None:
                text += f", prefill {prefill_tps:.0f} tok/s"
            if detail:
                text += f" ({detail})"
            self.events.add("bench", text, backend=bid)
            log.info("seed benchmark %s: %s", bid, text)
            self._status.update(state="done",
                                detail=detail or "seeds written to config",
                                decode_tps=decode_tps, prefill_tps=prefill_tps,
                                finished_at=time.time())
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - any failure lands as state=error
            self._finish_error(bid, f"{type(e).__name__}: {e}")
        finally:
            st = self.states.get(bid)
            if st is not None:
                st.backend.enabled = prior_enabled

    def _phase(self, state: str, detail: str) -> None:
        self._status.update(state=state, detail=detail)

    def _finish_error(self, bid: str, detail: str) -> None:
        self._status.update(state="error", detail=detail, finished_at=time.time())
        self.events.add("bench", f"seed benchmark failed: {detail}", backend=bid)
        log.warning("seed benchmark %s failed: %s", bid, detail)

    # ---------- phases ----------

    async def _settle(self, st) -> None:
        """Wait for the gateway's in-flight requests for this backend to
        drain (the engine itself may still serve other clients - nothing
        outside the gateway can be seen from here). Capped: a stuck job
        must not wedge the benchmark forever."""
        deadline = time.time() + SETTLE_CAP_S
        while st.active and time.time() < deadline:
            await asyncio.sleep(SETTLE_POLL_S)
        if st.active:
            self._status["detail"] = ("drain timed out; measuring anyway "
                                      "(results may be slow)")
        await asyncio.sleep(GRACE_S)

    def _client(self) -> httpx.AsyncClient:
        # trust_env=False / no redirects: same LAN-direct discipline as the
        # prober, discovery and test-connection; the key goes only to the
        # engine's own base_url.
        return httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=5.0),
            trust_env=False, follow_redirects=False)

    def _wire_model(self, st) -> str:
        """A wire id this engine actually serves (first entry of the
        client->wire map), or the gateway default when nothing is known."""
        try:
            wire = list(st.client_models().values())
        except Exception:  # noqa: BLE001 - discovery gaps must not block
            wire = []
        return wire[0] if wire else (self.config.settings.default_model or "")

    async def _chat_stream(self, client, b, model: str, prompt: str,
                           max_tokens: int):
        """One streaming completion. Yields (t, line) for every SSE line;
        the caller watches generation chunks and usage. Raises on any
        non-200 or transport failure (caught by _run as state=error)."""
        url = b.base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        key = b.resolved_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model": model,
                   "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens,
                   "stream": True,
                   "stream_options": {"include_usage": True}}
        async with client.stream("POST", url, json=payload,
                                 headers=headers) as resp:
            if resp.status_code != 200:
                body = (await resp.aread())[:200].decode("utf-8", "replace")
                raise RuntimeError(f"engine returned {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                yield time.time(), line

    @staticmethod
    def _gen_chunk(has_content: bool, has_reasoning: bool) -> bool:
        """A chunk that is generation: visible output or reasoning.
        Heartbeats, role-only chunks and empty deltas are not."""
        return has_content or has_reasoning

    async def _measure_decode(self, st, b) -> float:
        model = self._wire_model(st)
        if not model:
            raise RuntimeError("no model id known for this backend")
        t_first = t_last = None
        gen_chunks = 0
        usage_tokens = None
        async with self._client() as client:
            async for t, line in self._chat_stream(client, b, model,
                                                   DECODE_PROMPT, DECODE_TOKENS):
                has_c, has_r, usage = _sse_line_info(line)
                if self._gen_chunk(has_c, has_r):
                    gen_chunks += 1
                    t_first = t if t_first is None else t_first
                    t_last = t
                if usage:
                    n = usage.get("completion_tokens")
                    if isinstance(n, (int, float)) and not isinstance(n, bool) \
                            and n == n and n > 0:   # finite, positive
                        usage_tokens = float(n)
                    t_last = t
        if t_first is None or t_last is None:
            raise RuntimeError("engine produced no output for the decode probe")
        window = t_last - t_first
        if window < GEN_WINDOW_MIN_S:
            raise RuntimeError("decode window too small to measure "
                               f"({window * 1000:.0f} ms)")
        tokens = usage_tokens if usage_tokens else float(gen_chunks)
        return tokens / window

    async def _measure_prefill(self, st, b):
        """Slope of prompt tokens vs time-to-first-generation-chunk across
        two prompt sizes. Returns None (not an error) when the two TTFTs
        are too close apart to form a reliable slope."""
        model = self._wire_model(st)
        if not model:
            raise RuntimeError("no model id known for this backend")
        results = []
        async with self._client() as client:
            for prompt in (PREFILL_SMALL, PREFILL_LARGE):
                t_send = time.time()
                t_first = None
                usage_prompt = None
                async for t, line in self._chat_stream(client, b, model,
                                                       prompt, 1):
                    has_c, has_r, usage = _sse_line_info(line)
                    if t_first is None and self._gen_chunk(has_c, has_r):
                        t_first = t
                    if usage:
                        n = usage.get("prompt_tokens")
                        if isinstance(n, (int, float)) and not isinstance(n, bool) \
                                and n == n and n > 0:
                            usage_prompt = float(n)
                if t_first is None:
                    return None
                pt = usage_prompt if usage_prompt else float(_est_tokens(prompt))
                results.append((pt, t_first - t_send))
        (pt_a, ttft_a), (pt_b, ttft_b) = results
        if pt_b <= pt_a:
            return None
        slope_window = ttft_b - ttft_a
        if slope_window < SLOPE_WINDOW_MIN_S:
            return None
        return (pt_b - pt_a) / slope_window
