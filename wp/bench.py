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
  2. decode   - one discarded warm-up completion, then DECODE_REPS measured
                streaming completions with a reasoning-eliciting prompt;
                the median wins. tokens/sec = generated tokens over the
                first-to-last generation chunk window (usage.completion_tokens
                when the engine reports it, generation-chunk count
                otherwise). Reasoning chunks count as generation, so a
                thinking engine is measured in its reasoning regime -
                its slowest decode, and the regime real traffic spends
                most of its tokens in - and the run reports which regime
                it measured. The seed stays a prior: the learner refines
                it toward the real traffic blend within a few requests.
  3. prefill  - PREFILL_SAMPLES tagged streaming completions with
                max_tokens=1 at each of two prompt sizes: a fixed ~43-token
                anchor and a large prompt scaled to the backend's context
                window (the router extrapolates the measured slope to
                arbitrary job sizes, so the probe must reach a depth
                representative of real traffic). The fastest
                time-to-first-chunk per size wins (contention only ever
                adds latency, so the fastest sample is the cleanest);
                prompt-processing tokens/sec = the slope of (prompt tokens)
                / (time to first generation chunk) between the two sizes,
                which cancels the constant request overhead.
  4. cold     - opt-in. Force the engine cold through its family's control
                route (Basalt /sleep, Strata /unload) and time ONE minimal
                completion's time-to-first-generation-chunk: the price a
                real request pays when it arrives at a cold engine. The
                endpoint knowledge lives in the engine profile, never in
                user config; families without a verified control skip with
                a reason. "Cold" means what the engine means by it:
                Basalt's named sleep keeps the weights RAM-resident (the
                next request wakes it in seconds), Strata's unload is a
                full engine kill (the next request blocks on load for tens
                of seconds). Restore (wake/load) after measuring,
                best-effort; a failed restore warns but still writes the
                measured seed.
  5. write    - the measured values go through set_manual() and are saved
                to the config file; the backend's previous enabled state is
                restored. Without the cold phase seed_cold_load_s is left
                untouched.

Measurements are raw engine responses - the learner is never consulted or
written. One benchmark runs at a time across the whole gateway.

The temporary disable is interruption-safe. An intent marker (next to the
config file) records the pre-bench enabled state before the disable; every
ending path - success, error, cancel - persists the restore and clears the
marker. A marker still on disk at startup means the process died mid-run
(SIGKILL, crash, power loss): the gateway restores exactly the recorded
pre-bench state, so a backend disabled before the benchmark never comes
back enabled by accident.
"""
import asyncio
import json
import logging
import os
import time
import uuid

import httpx

from wp.engines import profile, resolved_family
from wp.proxy import _sse_line_info

log = logging.getLogger(__name__)

# --- tuning constants (not config keys: this is an on-demand admin tool) ---
SETTLE_CAP_S = 45.0        # max wait for the gateway to drain in-flight work
SETTLE_POLL_S = 0.5
GRACE_S = 0.3              # beat after the drain before measuring
DECODE_TOKENS = 256        # output tokens per decode rep (long enough that
                           # per-chunk jitter averages out: a 64-token window
                           # at fleet speeds is well under a second)
DECODE_REPS = 3            # measured reps; the median wins, one warm-up
                           # rep is discarded before them
PREFILL_SAMPLES = 2        # samples per prompt size; the fastest TTFT wins
GEN_WINDOW_MIN_S = 0.05    # below this the decode window is noise, not speed
SLOPE_WINDOW_MIN_S = 0.05  # below this the two prefill TTFTs are indistinguishable
REQUEST_TIMEOUT_S = 90.0   # per measurement request (connect included)
COLD_PROBE_TIMEOUT_S = 240.0  # the cold probe is the ONE request allowed to
                            # wait out a full engine load: Strata-class boxes
                            # reload from disk in tens of seconds and the
                            # measurement request blocks on it (REQUEST_TIMEOUT_S
                            # covers the warm phases).
COLD_PROMPT = "Reply with exactly one word: OK."

# The large prefill anchor scales with the backend's context window: a
# quarter of it, clamped. Floor = the fixed size used when the window is
# unknown or small; ceiling keeps the probe bounded (~30 s per sample on
# the slowest fleet boxes - a deeper probe would cost minutes and risk the
# per-request timeout).
PREFILL_LARGE_MIN_TOKENS = 4300
PREFILL_LARGE_MAX_TOKENS = 32768

# Fixed prompts. Sizes are chosen, not measured, because the slope uses
# the engine's own prompt_tokens (or the same chars/4 estimate the rest of
# waypoint uses) on both ends. The decode prompt must elicit well over
# DECODE_TOKENS of output on its own, so the window is never cut short by
# the model finishing its answer early. It also asks for reasoning: a
# thinking engine spends its window thinking, which is the slowest regime
# it decodes in, so the seed lands on the worst case rather than the burst
# speed a trivial prompt draws out.
_SENTENCE = ("The quick brown fox jumps over the lazy dog while the pair "
             "builds software together. ")
DECODE_PROMPT = ("Explain step by step, in detail, why the sky appears blue "
                 "during the day and red at sunset. Reason through the "
                 "physics carefully before answering, and write out your "
                 "whole line of thought - at least 400 words.")
PREFILL_SMALL = _SENTENCE * 2          # ~43 tokens


def prefill_large_tokens(backend) -> int:
    """Target token count for the large prefill anchor: a quarter of the
    backend's context window (0 = unknown), clamped to the floor/ceiling."""
    ctx = getattr(backend, "max_context", 0) or 0
    return min(max(ctx // 4, PREFILL_LARGE_MIN_TOKENS), PREFILL_LARGE_MAX_TOKENS)


def _prefill_large_prompt(backend) -> str:
    n = prefill_large_tokens(backend)
    sentences = max(1, n * 4 // len(_SENTENCE))
    return _SENTENCE * sentences


def _tagged(prompt: str) -> str:
    """A fresh unique tag per probe sample. Engines with prefix caches
    answer an identical prompt from cache (TTFT collapses), which would
    measure the cache instead of the engine - across samples of one run or
    across two runs of the benchmark. The tag breaks the prefix match; the
    slope uses the engine's own prompt_tokens, so the tag's few tokens are
    accounted for on both ends."""
    return f"[probe-{uuid.uuid4().hex[:12]}] {prompt}"


def _est_tokens(text: str) -> int:
    """The chars/4 heuristic every other waypoint token estimate uses."""
    return max(len(text) // 4, 1)


def _regime_label(share: float | None) -> str:
    """What the decode window actually measured, by the reasoning share of
    its generation chunks: a thinking engine spends most of the window
    reasoning (the slowest regime); a smaller share is a mix; zero means
    the engine never reasoned on this prompt. Empty = nothing measured."""
    if share is None:
        return ""
    if share >= 0.5:
        return "thinking"
    if share > 0:
        return "mixed"
    return "none"


# Interruption safety: the intent marker records the pre-bench enabled
# state so a hard kill mid-run cannot strand a backend in the wrong
# state. It sits next to the config file (same directory, atomic write).
INTENT_MARKER_NAME = "bench-intent.json"


def marker_path_for(config_path: str) -> str:
    """The intent-marker file for a config file: same directory."""
    return os.path.join(os.path.dirname(config_path), INTENT_MARKER_NAME)


def remove_intent_marker(path: str) -> None:
    """Delete the intent marker if present (idempotent)."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.warning("could not remove the bench intent marker %s: %s",
                    path, e)


class SeedBench:
    """Holds one run at a time. Constructed by the App with the live
    config/states/events and a save callback (App._save_config)."""

    def __init__(self, config, states, events, save, marker_path=None,
                 learner=None):
        self.config = config
        self.states = states
        self.events = events
        self._save = save
        # the live Learner (optional): writing seeds is an observation-
        # free path, so the App passes it in and the run re-evaluates the
        # seed-divergence latches against the fresh values (Learner.reseed)
        self.learner = learner
        # str or zero-arg callable -> path of the intent marker file;
        # None disables the durable record (unit tests may skip it).
        # The App always passes one, resolved lazily: _config_path is
        # set on the App before the first run.
        self._marker_path = marker_path
        self._task: asyncio.Task | None = None
        self._bid = ""
        self._status: dict = self._idle()

    # ---------- public surface ----------

    @staticmethod
    def _idle() -> dict:
        return {"state": "idle", "detail": "", "decode_tps": None,
                "prefill_tps": None, "regime": "",
                "cold_s": None, "cold_reason": "",
                "started_at": None, "finished_at": None}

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

    def start(self, bid: str, cold: bool = False) -> bool:
        """Begin a run. False when one is already in flight. cold=True adds
        the opt-in cold-load phase (families without a verified control
        skip with a reason)."""
        if self.running:
            return False
        self._bid = bid
        self._status = {"state": "settling",
                        "detail": "backend disabled; draining in-flight requests",
                        "decode_tps": None, "prefill_tps": None, "regime": "",
                        "cold_s": None, "cold_reason": "",
                        "started_at": time.time(), "finished_at": None}
        self._task = asyncio.create_task(self._run(bid, cold))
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

    async def _run(self, bid: str, cold: bool = False) -> None:
        st = self.states.get(bid)
        if st is None:
            self._finish_error(bid, "backend vanished before the benchmark started")
            return
        b = st.backend
        prior_enabled = b.enabled
        # Durable intent record BEFORE the disable: a hard kill mid-run
        # (SIGKILL, crash, power loss) skips every finally, and the next
        # startup recovers the pre-bench state from this marker. Fail
        # closed - never disable without it; an unwritable config
        # directory could not persist seeds either.
        try:
            self._write_intent(bid, prior_enabled)
        except OSError as e:
            self._finish_error(bid, "cannot write the bench intent marker "
                                    f"({e}); run refused")
            return
        # Out of routing for the whole measurement: the prober and the
        # occupancy monitor both skip disabled backends, and the router
        # never dispatches to one. Direct assignment (not set_manual):
        # `enabled` is not an auto field, and the prior value must not be
        # re-pinned as an edit.
        b.enabled = False
        disabled = True
        saved_after_restore = False
        decode_tps = None
        decode_share = None
        prefill_tps = None
        detail = ""
        try:
            await self._settle(st)
            if self.states.get(bid) is None:
                self._finish_error(bid, "backend deleted during the benchmark")
                return
            self._phase("decoding", f"measuring decode speed "
                                    f"({DECODE_TOKENS} tokens x {DECODE_REPS} reps)")
            decode_tps, decode_share = await self._measure_decode(st, b)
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
            cold_s = None
            cold_reason = ""
            if cold:
                self._phase("measuring_cold",
                            "forcing the engine cold and timing the wake")
                cold_s, cold_reason = await self._measure_cold(st, b)
                if cold_reason:
                    detail = ((detail + "; ") if detail else "") + \
                        f"cold load skipped: {cold_reason}"
            # restore BEFORE writing: the saved config file must not carry
            # the benchmark's temporary disable (the finally re-restores -
            # idempotent - for the error paths)
            b.enabled = prior_enabled
            # write what was measured
            if decode_tps is not None:
                b.set_manual("seed_decode_tps", round(decode_tps, 1))
            if prefill_tps is not None:
                b.set_manual("seed_prefill_tps", round(prefill_tps))
            if cold_s is not None:
                b.set_manual("seed_cold_load_s", round(cold_s, 1))
            if (decode_tps is not None or prefill_tps is not None
                    or cold_s is not None) and self.learner is not None:
                # seeds changed on an observation-free path: re-evaluate
                # the divergence latches against the fresh values
                # (Learner.reseed) - same reason as the admin PATCH door
                self.learner.reseed(bid, b.seed_prefill_tps,
                                    b.seed_cold_load_s)
            self._save()
            saved_after_restore = True
            regime = _regime_label(decode_share)
            text = (f"seed benchmark: decode {decode_tps:.1f} tok/s"
                    if decode_tps is not None else "seed benchmark: no speeds measured")
            if regime:
                text += f" ({regime})"
            if prefill_tps is not None:
                text += f", prefill {prefill_tps:.0f} tok/s"
            if cold_s is not None:
                text += f", cold load {cold_s:.1f} s"
            if detail:
                text += f" ({detail})"
            self.events.add("bench", text, backend=bid)
            log.info("seed benchmark %s: %s", bid, text)
            self._status.update(state="done",
                                detail=detail or "seeds written to config",
                                decode_tps=decode_tps, prefill_tps=prefill_tps,
                                regime=regime, cold_s=cold_s,
                                cold_reason=cold_reason,
                                finished_at=time.time())
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - any failure lands as state=error
            self._finish_error(bid, f"{type(e).__name__}: {e}")
        finally:
            st = self.states.get(bid)
            if st is not None:
                st.backend.enabled = prior_enabled
            # Persist the restore on every ending path AFTER a disable:
            # any config save that landed during the run (an admin write
            # serialises the whole live config) may have put the
            # temporary disable on disk. The success path already saved
            # after the restore. Paths that never disabled (marker write
            # refused, backend gone up front) change nothing and must not
            # rewrite the file over a concurrent admin edit.
            if disabled and not saved_after_restore:
                try:
                    self._save()
                except Exception as e:  # noqa: BLE001
                    log.warning("seed benchmark %s: could not persist the "
                                "restored config: %s", bid, e)
            self._clear_intent()

    # ---------- interruption safety ----------

    def _intent_file(self) -> str | None:
        p = self._marker_path
        if p is None:
            return None
        return str(p() if callable(p) else p)

    def _write_intent(self, bid: str, prior_enabled: bool) -> None:
        """Record the pre-bench state durably before the disable: atomic
        tmp+replace, the same discipline as the config save. A marker
        found at the next startup means the run ended with the process."""
        path = self._intent_file()
        if path is None:
            return
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"backends": {bid: bool(prior_enabled)},
                       "started_at": time.time()}, f)
        os.replace(tmp, path)

    def _clear_intent(self) -> None:
        path = self._intent_file()
        if path is None:
            return
        remove_intent_marker(path)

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

    async def _measure_decode(self, st, b) -> tuple[float, float]:
        """Warm-up rep (discarded) + DECODE_REPS measured reps, median wins.
        Returns (median tok/s, the reasoning share of that median rep).
        A single failed rep is skipped; the probe only errors when no rep
        produced a usable window."""
        model = self._wire_model(st)
        if not model:
            raise RuntimeError("no model id known for this backend")
        reps: list[tuple[float, float]] = []
        errors: list[str] = []
        async with self._client() as client:
            # warm-up: the same probe, thrown away - lets the engine reach
            # its steady state (clocks, caches) before the measured reps
            try:
                await self._decode_rep(client, b, model)
            except Exception as e:  # noqa: BLE001 - a failed warm-up is not fatal
                errors.append(f"warm-up {type(e).__name__}: {e}")
            for i in range(DECODE_REPS):
                try:
                    reps.append(await self._decode_rep(client, b, model))
                except Exception as e:  # noqa: BLE001 - skip, keep the rest
                    errors.append(f"rep {i + 1} {type(e).__name__}: {e}")
        if not reps:
            raise RuntimeError("decode probe produced no usable rep ("
                               + "; ".join(errors[:2]) + ")")
        reps.sort()
        return reps[len(reps) // 2]

    async def _decode_rep(self, client, b, model) -> tuple[float, float]:
        """One decode probe request; returns (tokens/sec over the generation
        window, the reasoning share of its chunks). Reasoning counts as
        generation, so on a thinking engine the window is the reasoning
        phase - and the share says which regime was actually measured."""
        t_first = t_last = None
        gen_chunks = 0
        reasoning_chunks = 0
        usage_tokens = None
        async for t, line in self._chat_stream(client, b, model,
                                               DECODE_PROMPT, DECODE_TOKENS):
            has_c, has_r, usage = _sse_line_info(line)
            if self._gen_chunk(has_c, has_r):
                gen_chunks += 1
                if has_r:
                    reasoning_chunks += 1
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
        share = reasoning_chunks / gen_chunks if gen_chunks else 0.0
        return tokens / window, share

    async def _measure_prefill(self, st, b):
        """Slope of prompt tokens vs time-to-first-generation-chunk across
        two prompt sizes, PREFILL_SAMPLES samples per size (fastest TTFT
        wins - contention only adds latency). Returns None (not an error)
        when the two TTFTs are too close apart to form a reliable slope;
        errors only when a size produced no usable sample at all."""
        model = self._wire_model(st)
        if not model:
            raise RuntimeError("no model id known for this backend")
        sizes = []
        errors: list[str] = []
        async with self._client() as client:
            for prompt in (PREFILL_SMALL, _prefill_large_prompt(b)):
                ttfts: list[float] = []
                prompt_tokens = None
                for i in range(PREFILL_SAMPLES):
                    try:
                        pt, ttft = await self._prefill_sample(
                            client, b, model, _tagged(prompt))
                    except Exception as e:  # noqa: BLE001 - skip, keep the rest
                        errors.append(f"sample {i + 1} {type(e).__name__}: {e}")
                        continue
                    ttfts.append(ttft)
                    prompt_tokens = pt
                if not ttfts:
                    raise RuntimeError("prefill probe produced no usable "
                                       "sample (" + "; ".join(errors[:2]) + ")")
                sizes.append((prompt_tokens, min(ttfts)))
        (pt_a, ttft_a), (pt_b, ttft_b) = sizes
        if pt_b <= pt_a:
            return None
        slope_window = ttft_b - ttft_a
        if slope_window < SLOPE_WINDOW_MIN_S:
            return None
        return (pt_b - pt_a) / slope_window

    async def _prefill_sample(self, client, b, model, prompt):
        """One max_tokens=1 probe; returns (prompt tokens, TTFT seconds)."""
        t_send = time.time()
        t_first = None
        usage_prompt = None
        async for t, line in self._chat_stream(client, b, model, prompt, 1):
            has_c, has_r, usage = _sse_line_info(line)
            if t_first is None and self._gen_chunk(has_c, has_r):
                t_first = t
            if usage:
                n = usage.get("prompt_tokens")
                if isinstance(n, (int, float)) and not isinstance(n, bool) \
                        and n == n and n > 0:
                    usage_prompt = float(n)
        if t_first is None:
            raise RuntimeError("engine produced no output for the prefill probe")
        pt = usage_prompt if usage_prompt else float(_est_tokens(prompt))
        return pt, t_first - t_send

    # ---------- cold phase (opt-in) ----------

    @staticmethod
    def _control_url(b, path: str) -> str:
        """Engine-root URL for a control route. base_url typically ends in
        /v1 (the OpenAI surface) while control routes live at the host
        root - the same strip Backend.effective_health_url uses."""
        base = b.base_url.rstrip("/")
        host = base[: -len("/v1")] if base.endswith("/v1") else base
        return host + path

    def _control_headers(self, b) -> dict:
        """Both profiled families gate control routes the same way
        (source-read 2027-01-01): JSON content type, no foreign Origin,
        and the backend's API key when the engine has one configured.
        httpx sets the content type from json=...; a server-side request
        carries no Origin; the key rides along when present (harmless if
        the engine runs keyless)."""
        headers = {}
        key = b.resolved_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    async def _force_cold(self, client, b, cold_ctl, model) -> str:
        """POST the family's sleep route. "" on success, else the reason
        the cold phase skips with."""
        url = self._control_url(b, cold_ctl.sleep_path)
        # needs_model families (Basalt) refuse anything but a named model:
        # an empty control body is a GLOBAL hold. The caller has already
        # refused to get here without a model id.
        body = {"model": model} if cold_ctl.needs_model else {}
        try:
            resp = await client.post(url, json=body,
                                     headers=self._control_headers(b))
        except Exception as e:  # noqa: BLE001 - transport failure is a skip
            return f"cold force failed ({type(e).__name__}: {e})"
        if resp.status_code == 200:
            return ""
        hints = {401: "engine rejected the control key",
                 403: "engine rejected the control key",
                 404: "control route or model not found",
                 409: "engine is busy and refused the cold force",
                 501: "engine does not support this control route"}
        why = hints.get(resp.status_code,
                        f"engine returned HTTP {resp.status_code}")
        return f"cold force failed ({why})"

    async def _restore_warm(self, client, b, cold_ctl, model) -> None:
        """Best-effort POST of the family's wake route. A failure is a
        warning, never a run failure: both profiled families self-heal
        without it (Basalt auto-wakes on the next request; Strata's
        ensure_loaded() starts the engine when the next generation request
        arrives)."""
        url = self._control_url(b, cold_ctl.wake_path)
        body = {"model": model} if cold_ctl.needs_model else {}
        try:
            resp = await client.post(url, json=body,
                                     headers=self._control_headers(b))
            if resp.status_code != 200:
                log.warning("bench cold phase: wake POST %s returned %s; "
                            "the engine self-loads on the next request",
                            url, resp.status_code)
        except Exception as e:  # noqa: BLE001 - best-effort by contract
            log.warning("bench cold phase: wake POST %s failed (%s); the "
                        "engine self-loads on the next request", url, e)

    async def _measure_cold(self, st, b) -> tuple[float | None, str]:
        """Force the engine cold through its family's control route, then
        time ONE minimal completion's time-to-first-generation-chunk: the
        price a real request pays when it arrives cold. Returns
        (seconds, reason) - reason is "" when measured, a skip explanation
        otherwise. "Cold" means what the engine means by it (the profile
        note says which): Basalt's named sleep keeps the weights
        RAM-resident (the next request wakes it in seconds), Strata's
        unload is a full engine kill (the next request blocks on load for
        tens of seconds). The measurement request itself wakes the engine -
        that wait IS the number.

        Cancellation mid-probe may leave the engine cold; both profiled
        families self-load on the next request, so no restore is forced on
        the cancel path."""
        fam = resolved_family(b, st.observed, st.detected)
        cold_ctl = profile(fam).cold
        if cold_ctl is None:
            return None, ("no verified cold control for this engine family"
                          + (f" ('{fam}')" if fam else " (unidentified)")
                          + "; the OpenAI surface cannot force an unload")
        model = self._wire_model(st)
        if cold_ctl.needs_model and not model:
            # never send Basalt an empty control body: that is a GLOBAL hold
            return None, ("no model id known and this family's control "
                          "body must name the model")
        timeout = httpx.Timeout(COLD_PROBE_TIMEOUT_S, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False,
                                     follow_redirects=False) as client:
            why = await self._force_cold(client, b, cold_ctl, model)
            if why:
                return None, why
            t_send = time.time()
            t_first = None
            try:
                async for t, line in self._chat_stream(client, b, model,
                                                       _tagged(COLD_PROMPT), 1):
                    has_c, has_r, _ = _sse_line_info(line)
                    if t_first is None and self._gen_chunk(has_c, has_r):
                        t_first = t
            except Exception as e:  # noqa: BLE001 - probe failure is a skip
                await self._restore_warm(client, b, cold_ctl, model)
                return None, f"cold probe failed ({type(e).__name__}: {e})"
            await self._restore_warm(client, b, cold_ctl, model)
            if t_first is None:
                return None, "cold probe produced no output"
            return t_first - t_send, ""
