"""Predictive router: ETA scoring + router-side dispatch queue.

Core rule (mission): send each request to the machine expected to finish it
soonest, counting queue residue, cold load, prompt processing and generation.

Queue discipline (approval change 1): requests wait IN THE ROUTER, and every
waiting request is re-evaluated whenever
  - a slot frees (request completes or is cancelled),
  - a machine goes on/offline or loaded/idle/loading changes,
  - a job overruns its estimate (proxy reports it; job is re-queued, possibly
    onto a different machine, as long as no output has started).
Waiting is bounded by aging: a job's dispatch priority is its ETA shrunk by
how long it has waited, so a long request cannot starve behind a stream of
short ones (test: starvation test in tests/test_router.py).

Anti-stall (found by the benchmark's queue-cap storm): a machine running a
job that overruns its estimate (contention episodes) used to keep winning
the sort with a stale "ready now" residue while other machines idled. Two
guards: stale in-flight ETAs are priced by the overrun so far, and a job
that has waited divert_wait_s behind a full best machine escapes to the
best backend with a free slot right now.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field

from .backends import BackendState, InFlightHandle, State
from .config import Config
from .stats import Learner

log = logging.getLogger("waypoint.router")

INF = float("inf")


@dataclass
class Job:
    """One client request awaiting routing + dispatch."""
    rid: str
    input_tokens: int
    output_pred: float                 # predicted output tokens (router estimate)
    needs_tools: bool = False
    needs_vision: bool = False
    model: str = ""                    # client-facing model name (mapped per backend at dispatch)
    session_key: str = ""              # stickiness
    created_at: float = field(default_factory=time.time)
    # filled by router
    backend_id: str | None = None
    handle: InFlightHandle | None = None
    avoid: set = field(default_factory=set)     # backends that already failed this job
    sticky_preferred: str = ""
    breakdown: dict = field(default_factory=dict)   # why this backend won
    _event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    @property
    def age_s(self) -> float:
        return time.time() - self.created_at


@dataclass
class EtaBreakdown:
    backend_id: str
    total: float
    load_wait: float = 0.0
    queue_wait: float = 0.0
    prefill: float = 0.0
    decode: float = 0.0
    cache_discount: float = 0.0
    reason: str = ""
    # 0.5.0 observability: the inputs behind the price, so a decision can be
    # read back ("generation priced at N tokens", "cache credit pays R of
    # prefill"). cache_remainder is None when no credit was granted.
    out_pred: float = 0.0
    cache_remainder: float | None = None


class Router:
    def __init__(self, config: Config, states: dict[str, BackendState], learner: Learner,
                 *, aging_tau_s: float = 30.0, cache_hit_factor: float = 0.15,
                 max_queue_wait_s: float = 120.0, divert_wait_s: float = 20.0):
        self.config = config
        self.states = states
        self.learner = learner
        self.aging_tau = aging_tau_s
        self.cache_hit_factor = cache_hit_factor
        self.max_queue_wait = max_queue_wait_s
        # anti-stall escape: after waiting this long behind a full best
        # machine, take the best machine that actually has a free slot now
        self.divert_wait_s = divert_wait_s
        self.waiting: list[Job] = []
        self._lock = asyncio.Lock()
        self.decisions: list[dict] = []        # recent routing reasons for dashboard
        self._dec_lock = asyncio.Lock()

    # ---------- estimation ----------
    def _backend_eta(self, st: BackendState, job: Job, now: float | None = None) -> EtaBreakdown:
        now = now or time.time()
        b = st.backend
        br = EtaBreakdown(backend_id=b.id, total=INF)

        # capability filter
        if not b.enabled:
            br.reason = "disabled"
            return br
        # thermal hold (0.4.5): the guard latched this box hot; routing
        # skips it until a proven cool reading releases the latch. This is
        # a runtime gate, not the user's enabled flag - a manual disable
        # survives a cool-down and vice versa.
        if st.thermal_hold:
            t = f"{st.temp_c:.1f} C" if st.temp_c is not None else "temp unknown"
            br.reason = f"thermal hold ({t})"
            return br
        if job.needs_tools and not b.tools:
            br.reason = "no tool support"
            return br
        if job.needs_vision and not st.eff("vision"):
            br.reason = "no vision"
            return br
        served = st.client_models()
        if job.model and served and job.model not in served:
            br.reason = f"does not serve {job.model}"
            return br
        ctx = st.eff("max_context")
        if ctx and job.input_tokens > ctx:
            br.reason = "context too large"
            return br
        if b.id in job.avoid:
            br.reason = "avoided (already failed this request)"
            return br

        # machine state -> load wait
        stats = self.learner.get(b.id)
        cold = stats.cold_load_s or b.seed_cold_load_s
        if st.state == State.OFFLINE:
            br.reason = "offline"
            return br
        if st.state in (State.UNKNOWN, State.ONLINE_IDLE, State.ONLINE_LOADING):
            # UNKNOWN = freshly added, never probed: charge the cold prior
            # like an idle box so early jobs are not dumped onto an
            # unverified machine before the first probe lands.
            br.load_wait = cold
        elif st.state == State.ONLINE_LOADED:
            # Phantom-cold hedge (0.4.1 fix 5): the engine unloads its model
            # after idle_unload_s without traffic, but Waypoint's state
            # machine only learns that at the next probe - in the gap the box
            # still reads online_loaded while really being cold. A dispatch
            # into that gap gets a warm-TTFT promise the engine cannot keep
            # (the load folds into the prefill window and the watchdog kills
            # it). Charge the cold wait whenever the idle timer SHOULD have
            # fired already: last_busy is when the engine's own timer last
            # restarted; last_change (state transitions) covers a box never
            # dispatched through Waypoint.
            iu = st.eff("idle_unload_s")
            if iu > 0:
                last = st.last_busy if st.last_busy is not None else st.last_change
                if now - last >= iu:
                    br.load_wait = cold

        # queue residue: single/multi-slot engines process serially per slot.
        # Each active request has a predicted finish (dispatched_at + eta).
        slots = max(st.eff("slots"), 1)
        if len(st.active) >= slots:
            live = [a for a in st.active if not a.done]
            if live:
                # A handle whose predicted finish has ALREADY passed but whose
                # job still runs is stale (the real fleet's contention episodes
                # do exactly this: a job predicted at 85 tok/s crawls at 5).
                # Pricing the stale residue as 0 would make a stuck machine
                # look "ready now" and pile the whole queue up behind it while
                # other machines idle; price the overrun so far instead.
                eff = []
                for a in live:
                    pred_finish = a.dispatched_at + a.eta_total_s
                    eff.append(pred_finish if pred_finish >= now
                               else now + (now - pred_finish))
                br.queue_wait = max(0.0, min(eff) - now)
        elif st.state == State.ONLINE_IDLE:
            # the waking request (if any) will occupy the slot; our load_wait covers it
            pass

        # prefill + cache discount (stickiness)
        prefill_tps = stats.prefill_tps or b.seed_prefill_tps or 1500.0
        # Token-ratio correction (storm fix 3): prefill_tps is learned in
        # ENGINE tokens (usage.prompt_tokens) while job.input_tokens is the
        # chars/4 estimate - on structured prompts (JSON tools/args) the
        # estimate undercounts and the window would be priced on work the
        # engine never sees, shortening every TTFT deadline. Scale by the
        # learned ratio. The >0 guard: the SELECT loader turns a NULL column
        # (hand-edited row) into 0, and a 0 ratio would zero the window and
        # make every box look instant.
        ratio = stats.token_ratio if stats.token_ratio > 0 else 1.0
        br.prefill = job.input_tokens * ratio / prefill_tps
        if job.session_key and job.sticky_preferred == b.id:
            # This box already prefilled this conversation's prefix, so most
            # of the prefill work is skipped: cache_discount is the seconds
            # saved (display only) and total subtracts it ONCE - see the
            # README formula. 0.5.0 (workstream A): the fraction still paid
            # comes from the engine's OWN cache telemetry (learned per
            # backend from evidenced completions, shrunk toward the static
            # inference while evidence is thin); with no usable evidence the
            # static hit_factor stands (0.15 = ~85% prefix reuse assumed).
            # br.prefill itself stays FULL: the TTFT watchdog deadline must
            # face the undiscounted prefill - the discount only ever shrinks
            # the routing ETA (0.4.3 invariant).
            remainder = self.learner.cache_remainder(b.id, prior=self.cache_hit_factor,
                                                     now=now)
            if remainder is None:
                remainder = self.cache_hit_factor
            br.cache_discount = br.prefill * (1 - remainder)
            br.cache_remainder = remainder

        # decode
        decode_tps = stats.decode_tps or b.seed_decode_tps or 50.0
        out_pred = max(job.output_pred, 1)
        br.decode = out_pred / decode_tps
        br.out_pred = out_pred

        br.total = br.load_wait + br.queue_wait + br.prefill + br.decode - br.cache_discount
        parts = []
        if br.load_wait:
            parts.append(f"cold load {br.load_wait:.0f}s")
        if br.queue_wait:
            parts.append(f"queue {br.queue_wait:.1f}s")
        if br.cache_discount >= 0.05:
            # below ~0.05 s the saving rounds to 0.0 in the UI; claiming
            # "cached prompt saves 0.0s" only confused readers (live-trial bug)
            parts.append(f"cached prompt saves {br.cache_discount:.1f}s")
        br.reason = ", ".join(parts) if parts else "ready now"
        return br

    def score_all(self, job: Job) -> list[EtaBreakdown]:
        return [self._backend_eta(self.states[bid], job) for bid in self.states]

    def best_backend(self, job: Job) -> EtaBreakdown | None:
        cands = [br for br in self.score_all(job) if br.total < INF]
        if not cands:
            return None
        return min(cands, key=lambda br: br.total)

    def _best_free_slot(self, job: Job) -> EtaBreakdown | None:
        """Best-ETA backend that has a free slot right now (divert escape)."""
        cands = []
        for br in self.score_all(job):
            if br.total == INF:
                continue
            st = self.states[br.backend_id]
            if len(st.active) < max(st.eff("slots"), 1):
                cands.append(br)
        return min(cands, key=lambda br: br.total) if cands else None

    # ---------- dispatch queue ----------
    async def submit(self, job: Job) -> tuple[str, BackendState, InFlightHandle, EtaBreakdown]:
        """Block until the job is dispatched to a backend. Returns (backend_id, state, handle, breakdown).

        Raises TimeoutError if the job waits longer than max_queue_wait.
        On cancellation (client disconnect) the job is removed from the queue
        and any slot grabbed in a dispatch race is released.
        """
        async with self._lock:
            self.waiting.append(job)
        timer: asyncio.TimerHandle | None = None
        try:
            await self._pump()
            if not job._event.is_set():
                # Nothing dispatched us (best machine full): arm a one-shot
                # re-evaluation so the divert escape can fire even if no
                # other event (completion, probe, arrival) ever comes.
                loop = asyncio.get_running_loop()
                timer = loop.call_later(
                    self.divert_wait_s,
                    lambda: loop.create_task(self.on_event("divert_check")))
            while True:
                try:
                    await asyncio.wait_for(job._event.wait(), timeout=self.max_queue_wait)
                    if job.backend_id:
                        # An admin DELETE can land between dispatch and this
                        # resume: states no longer holds the backend. Same
                        # verdict as the cancelled-dispatch path below -
                        # chat()'s (TimeoutError, RuntimeError) handler
                        # turns it into a clean 502 instead of a KeyError
                        # escaping past every guard.
                        st = self.states.get(job.backend_id)
                        if st is None:
                            raise RuntimeError(
                                f"backend {job.backend_id} was removed after dispatch")
                        return job.backend_id, st, job.handle, job.breakdown
                    raise RuntimeError("dispatch cancelled")
                except asyncio.TimeoutError:
                    async with self._lock:
                        if job in self.waiting:
                            self.waiting.remove(job)
                    if job.backend_id and job.handle and not job.handle.done:
                        # dispatch raced with the timeout: release the slot
                        await self.finish(job)
                    raise TimeoutError(f"job {job.rid} waited > {self.max_queue_wait}s in router queue")
        except asyncio.CancelledError:
            async with self._lock:
                if job in self.waiting:
                    self.waiting.remove(job)
                elif job.backend_id and job.handle and not job.handle.done:
                    self.release_slot(job)
                    # A cancelled task never reaches finish(): without a
                    # nudge, nobody re-pumps for the freed slot and the next
                    # waiter stalls until its own divert timer (or the queue
                    # cap). finish() itself is not cancellation-safe here
                    # (its awaits would be cancelled too) - schedule the
                    # pump as a detached task instead.
                    try:
                        asyncio.get_running_loop().create_task(
                            self.on_event("slot_freed"))
                    except RuntimeError:
                        pass   # loop is closing: nothing left to dispatch
            raise
        finally:
            if timer is not None:
                timer.cancel()

    def cancel(self, job: Job) -> None:
        """Remove a job from the waiting list (proxy calls this on client disconnect)."""
        async def _rm():
            async with self._lock:
                if job in self.waiting:
                    self.waiting.remove(job)
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                loop.create_task(_rm())
        except RuntimeError:
            pass
        job._event.set()   # unblock any waiter so it can observe cancellation

    def _priority(self, job: Job) -> float:
        """Dispatch priority: lower = sooner. ETA shrunk by age (anti-starvation):
        a job that has waited aging_tau seconds is treated as if it were aging_tau
        seconds faster to finish, which guarantees eventual dispatch under load."""
        br = self.best_backend(job)
        eta = br.total if br else INF
        if eta == INF:
            return INF
        return eta / (1.0 + job.age_s / self.aging_tau)

    async def _pump(self) -> None:
        """Re-evaluate all waiting jobs and dispatch whatever fits now.
        Called on every triggering event: completion, state change, overrun.

        Walks the aging-sorted queue and dispatches the FIRST job whose best
        backend has a free slot - it must not stop at the head: with several
        jobs preferring the same (currently full) machine, a head-only check
        would block jobs that could run elsewhere right now (head-of-line
        blocking; the benchmark's queue-cap storm traced to exactly this).
        Skipping a job whose best backend is full keeps its queue-residue ETA
        for the next pass, so ordering stays honest; the aging term still
        bounds how long any job can be passed over."""
        while True:
            dispatched = False
            async with self._lock:
                self._reap_zombies()
                if not self.waiting:
                    return
                # sort by priority (aging-adjusted ETA)
                self.waiting.sort(key=self._priority)
                for idx, job in enumerate(self.waiting):
                    br = self.best_backend(job)
                    if br is None or br.total == INF:
                        continue        # nobody can take this job
                    st = self.states[br.backend_id]
                    slots = max(st.eff("slots"), 1)
                    if len(st.active) >= slots:
                        # Best-ETA backend is full. A young job keeps its
                        # place (the queue residue is honestly priced into
                        # its ETA). An old one escapes to the best backend
                        # that actually has a free slot NOW: without this,
                        # a machine stuck on an overrun job keeps winning
                        # the sort with a near-zero residue while other
                        # machines idle and the queue runs to its cap.
                        if job.age_s < self.divert_wait_s:
                            continue
                        alt = self._best_free_slot(job)
                        if alt is None:
                            continue    # nothing free anywhere; keep waiting
                        br = alt
                        st = self.states[br.backend_id]
                        slots = max(st.eff("slots"), 1)
                    # dispatch
                    self.waiting.pop(idx)
                    # decision-time picture: scores of every capable backend
                    # as they stood when this backend was chosen
                    alts = {x.backend_id: round(x.total, 2)
                            for x in self.score_all(job) if x.total < INF}
                    handle = InFlightHandle(
                        rid=job.rid, dispatched_at=time.time(),
                        eta_total_s=br.prefill + br.decode - br.cache_discount + br.load_wait,
                        # TTFT faces the FULL prefill, NOT the cache-discounted
                        # one. The sticky cache discount is an optimisation that
                        # cannot be promised at dispatch: the engine may have
                        # evicted the prefix, the prompt may share nothing with
                        # the last one, or a killed partial prefill may never
                        # have been cached. Pricing the watchdog on an assumed
                        # hit (the old 85%-reuse guess) turned every cache MISS
                        # into a false kill - the live sticky stall, where a
                        # 100k+ token prefill needing ~130 s was cut at a ~26 s
                        # window and retried forever. A cache hit can only bring
                        # the first token EARLIER than this deadline, never
                        # later, so the honest worst case (full prefill) is the
                        # safe deadline. eta_total_s keeps the discount: it is a
                        # routing estimate, not a kill threshold.
                        first_token_expected_at=time.time() + br.load_wait
                        + br.prefill,
                    )
                    st.active.append(handle)
                    st.last_busy = time.time()
                    job.backend_id = br.backend_id
                    job.handle = handle
                    # scoring happens at dispatch time (the slot has just
                    # freed), so a job that waited must lead with the wait -
                    # the old "ready now (queued 20.0s for a slot)" read as
                    # a contradiction next to the waited column
                    reason = self._dispatch_reason(job, br)
                    job.breakdown = {"eta_s": round(br.total, 2), "reason": reason,
                                     "waited_s": round(job.age_s, 2),
                                     "parts": self._parts(br), "scores": alts}
                    job._event.set()
                    dispatched = True
                    await self._record_decision(job, br, reason=reason, alts=alts)
                    break
            if not dispatched:
                return

    async def on_event(self, kind: str, detail: str = "") -> None:
        """External trigger for re-evaluation: 'slot_freed', 'state_change', 'overrun'."""
        await self._pump()

    async def finish(self, job: Job, outcome: str | None = None) -> None:
        """Request finished (or cancelled after dispatch): free the slot, re-pump.

        outcome: how the stream ended, when the caller knows - None or "done"
        stamps the measured duration as before; "cancelled"/"upstream_error"
        is recorded on the decision row too, so the dashboard can mark it."""
        if job.backend_id and job.handle:
            st = self.states.get(job.backend_id)
            if st is not None:
                st.last_busy = time.time()   # engine idle timer restarts on output
            self.release_slot(job)
            await self._stamp_actual(job, outcome)
        await self.on_event("slot_freed")

    async def _stamp_actual(self, job: Job, outcome: str | None = None) -> None:
        """Attach the real duration to this job's decision record so the
        dashboard can show 'actual' beside the predicted ETA. Newest
        decision for the rid wins (an overrun re-queue appended a second).
        A non-"done" outcome is recorded on the row as well."""
        async with self._dec_lock:
            for d in reversed(self.decisions):
                if d["rid"] == job.rid and "actual_s" not in d:
                    d["actual_s"] = round(time.time() - d["ts"], 2)
                    if job.handle and job.handle.first_token_at:
                        d["ttft_s"] = round(job.handle.first_token_at - d["ts"], 2)
                    if outcome and outcome != "done":
                        d["outcome"] = outcome
                    break

    async def stamp_cancelled(self, job: Job) -> None:
        """Stamp a dispatched job's decision row cancelled WITHOUT touching
        slots or the queue: the pre-output client-disconnect path frees the
        handle synchronously, so only the dashboard record is missing. The
        caller is already unwinding a cancellation - this must not raise."""
        try:
            await self._stamp_actual(job, "cancelled")
        except Exception:  # noqa: BLE001 - cosmetic stamp, never block teardown
            pass

    def release_slot(self, job: Job) -> None:
        """Synchronously free the slot a dispatched job holds. Idempotent and
        safe from ANY context: cancellation can interrupt an await, so a
        teardown path that must not lose the slot (stream closing under a
        client disconnect) releases first, then calls finish() for the async
        bookkeeping. Tolerates the backend having been hot-removed (admin
        DELETE) from states mid-flight: a dead bookkeeping reference must
        never stall the dispatch queue."""
        if job.backend_id and job.handle:
            job.handle.done = True
            st = self.states.get(job.backend_id)
            if st is not None:
                try:
                    st.active.remove(job.handle)
                except ValueError:
                    pass

    def _reap_zombies(self) -> None:
        """Detach in-flight handles whose request must already be dead.

        Every teardown path releases its slot; if one ever misses it (a task
        cancelled between awaits, a stream generator garbage-collected before
        it was ever iterated), the orphaned handle keeps the box "full"
        forever - active=1 on an idle machine, and the whole dispatch queue
        deadlocks behind the phantom (the live 0.3.0 incident).
        request_timeout_s is the upstream ceiling (httpx kills stalled
        streams), so a handle with no sign of life for that long plus a
        margin cannot belong to a live request. Age is measured from
        last_tick (updated by the proxy per chunk), falling back to
        dispatch time: a stream that is still producing output is ALIVE no
        matter how old it is - httpx bounds idle gaps, not total stream
        time, and reaping a live handle would free a phantom slot and
        oversubscribe the box. An orphan (its proxy task died without
        teardown) stops ticking and ages out after the limit. Every pump
        pass sweeps: each arrival, completion or state change triggers it.
        """
        limit_s = self.config.settings.request_timeout_s + 60.0
        now = time.time()
        for bid, st in self.states.items():
            for h in [h for h in st.active if not h.done]:
                age_s = now - (h.last_tick or h.dispatched_at)
                if age_s > limit_s:
                    st.active.remove(h)
                    h.done = True
                    log.warning("reaped zombie handle %s on %s: no sign of "
                                "life for %.0fs > %.0fs limit", h.rid, bid,
                                age_s, limit_s)

    @staticmethod
    def _dispatch_reason(job: Job, br: EtaBreakdown) -> str:
        """Reason string as recorded at dispatch: lead with the wait (if any),
        then what the request still faces on the box it landed on."""
        if job.age_s < 0.05:
            return br.reason
        head = f"queued {job.age_s:.1f}s for a slot"
        return f"{head}, starts now" if br.reason == "ready now" else f"{head}, then {br.reason}"

    @staticmethod
    def _parts(br: EtaBreakdown) -> dict:
        """Numeric ETA breakdown for the dashboard (hover detail): every
        component that sums (minus the cache saving) to eta_s, plus the
        0.5.0 pricing inputs (output-length prediction, cache credit) so a
        decision can be read back against its actual."""
        return {"load_wait_s": round(br.load_wait, 2),
                "queue_wait_s": round(br.queue_wait, 2),
                "prefill_s": round(br.prefill, 2),
                "decode_s": round(br.decode, 2),
                "cache_saves_s": round(br.cache_discount, 2),
                "out_pred": round(br.out_pred),
                "cache_remainder": (round(br.cache_remainder, 3)
                                    if br.cache_remainder is not None else None)}

    async def _record_decision(self, job: Job, br: EtaBreakdown, reason: str,
                               alts: dict | None = None) -> None:
        async with self._dec_lock:
            self.decisions.append({
                "ts": time.time(), "rid": job.rid, "model": job.model,
                "backend": br.backend_id, "eta_s": round(br.total, 2),
                "reason": reason, "waited_s": round(job.age_s, 2),
                "parts": self._parts(br),
                "alternatives": alts or {},
            })
            if len(self.decisions) > 200:
                self.decisions = self.decisions[-200:]