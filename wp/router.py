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

Queue admission is ADAPTIVE (product rule: derive it from the fleet in
front of you, never a fixed cap): how long a job may wait is computed from
the in-system times jobs of the CURRENT regime actually take (floor:
max_queue_wait_s; ceiling: queue_ceiling_s if set), and re-evaluated while
the job waits, so observations that arrive later extend it. A shed is
retryable - QueueShed becomes 429 + Retry-After at the proxy, never a
terminal 502 - and a fleet that shows no progress at all (wedged handles,
leaked slots) sheds waiters after the stall limit instead of making them
queue behind a corpse.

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
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from .backends import BackendState, InFlightHandle, State, needs_swap
from .config import Config
from .occupancy import busy_now
from .shadow import ShadowTracker
from .stats import Learner

log = logging.getLogger("waypoint.router")

INF = float("inf")


class QueueShed(Exception):
    """Retryable queue-admission refusal - the 0.5.1 replacement for the
    terminal 502 the fixed queue cap produced.

    A waiter that passes its adaptive deadline (_queue_deadline_s), or that
    faces a fleet with no sign of life, is SHED: removed from the queue at
    once, carrying a drain-based Retry-After hint. The proxy answers
    429 + Retry-After and the client may retry - a shed is an admission
    decision the client can act on, never a failure it cannot.
    """

    def __init__(self, rid: str, reason: str, retry_after_s: float):
        self.rid = rid
        self.reason = reason
        self.retry_after_s = retry_after_s
        super().__init__(f"job {rid} shed from router queue: {reason}")


@dataclass
class Job:
    """One client request awaiting routing + dispatch."""
    rid: str
    input_tokens: int
    output_pred: float                 # predicted output tokens (router estimate)
    gen_cap: float = 0.0               # client's max_tokens hard cap (0 = unset)
    needs_tools: bool = False
    needs_vision: bool = False
    model: str = ""                    # client-facing model name (mapped per backend at dispatch)
    session_key: str = ""              # stickiness
    created_at: float = field(default_factory=time.time)
    # set by submit() on EVERY (re-)queue entry: the adaptive deadline and
    # the lifetime observation measure from here, so a failover re-queue is
    # judged on its own wait, not on the request's total age.
    queued_at: float = 0.0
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
    # 0.8.3: load_wait is a model-evict+reload (engine resident on a
    # different model), not an idle-box wake. Diagnostic only - the charge
    # itself is the same cold prior.
    model_swap: bool = False


def context_gate(st: BackendState, job: Job, learner: Learner) -> str:
    """Why this request cannot run on st's window - "" when it fits.

    ONE gate, every path (ETA routing AND the fast/best alias candidates):
    on a mixed fleet a request that cannot fit the small window must never
    land there. Engines that context-shift instead of erroring answer 200
    with the oldest tokens silently dropped - no error anywhere - so the
    only defense is not routing it there.

    The PROMPT must fit. job.input_tokens is the chars/4 estimate, which
    undercounts on structured prompts (JSON tools/args): it is scaled by
    the learned token_ratio, the same correction the prefill ETA uses.

    The client's max_tokens does NOT gate (0.8.1). When prompt + cap
    exceed the window the engine truncates generation at the limit
    (finish_reason=length) - the same native behaviour a cap AT the window
    always had - so refusing would 503 requests the engine answers with
    room to spare: the learned ratio is an EWMA of the fleet's denser
    traffic and over-prices prose-heavy prompts. The old rule was also
    inconsistent - a cap one token below the window refused while a cap
    AT it routed. The prompt alone decides now. Generation with no
    explicit cap is likewise not gated: the learned output prediction is
    a typical, not a bound.

    Unknown window (0): no gate - the AUTO-field contract; pin it manually
    or let detection fill it.
    """
    ctx = st.eff("max_context")
    if not ctx:
        return ""
    ratio = learner.get(st.id).token_ratio
    est = job.input_tokens * (ratio if ratio > 0 else 1.0)
    if est > ctx:
        return "context too large"
    return ""


def capability_reason(st: BackendState, job: Job, learner: Learner) -> str:
    """Why this backend cannot serve this request AT ALL - "" when it can.

    ONE filter, every path that asks "can this box serve this?" (ETA
    routing, the proxy's alias candidates, the no-capable 503
    diagnostics): disabled / tools / vision / model / context window.
    Machine state is deliberately NOT part of it - offline or thermal
    decides WHEN a capable backend can serve, not WHETHER it is capable.
    The window gate judges the prompt alone (0.8.1): a client cap that
    overflows truncates generation natively, never a refusal.
    """
    b = st.backend
    if not b.enabled:
        return "disabled"
    if job.needs_tools and not b.tools:
        return "no tool support"
    if job.needs_vision and not st.eff("vision"):
        return "no vision"
    served = st.client_models()
    if job.model and served and job.model not in served:
        return f"does not serve {job.model}"
    return context_gate(st, job, learner)


class Router:
    def __init__(self, config: Config, states: dict[str, BackendState], learner: Learner,
                 *, aging_tau_s: float = 30.0, cache_hit_factor: float = 0.15,
                 max_queue_wait_s: float = 120.0, divert_wait_s: float = 20.0,
                 divert_slop: float = 0.25,
                 queue_deadline_margin: float = 1.4, queue_ceiling_s: float = 0.0,
                 queue_stall_limit_s: float = 0.0, queue_poll_tick_s: float = 5.0):
        self.config = config
        self.states = states
        self.learner = learner
        self.aging_tau = aging_tau_s
        self.cache_hit_factor = cache_hit_factor
        # adaptive queue admission (0.5.1): max_queue_wait_s is the FLOOR of
        # the deadline, not a hard cap - see _queue_deadline_s.
        self.max_queue_wait = max_queue_wait_s
        self.queue_deadline_margin = queue_deadline_margin
        self.queue_ceiling_s = queue_ceiling_s
        self.stall_limit_s = queue_stall_limit_s
        # wake resolution for the ROLLING re-evaluation: a waiter checks its
        # (possibly extended) deadline this often, not once at admission.
        self._poll_tick_s = queue_poll_tick_s
        # rolling observations the deadline derives from (product rule: the
        # fleet in front of you sizes its own waits - no fleet constants):
        # in-system seconds of jobs that completed normally in the CURRENT
        # regime, plus completion timestamps for the drain-rate Retry-After.
        self._lifetimes: deque[float] = deque(maxlen=64)
        self._finish_ts: deque[float] = deque(maxlen=256)
        # shed observability (0.5.2): a shed used to be visible ONLY
        # in the 429 response body - the decision log had no shed rows and
        # nothing counted them, so saturation was invisible after the fact.
        # Every shed now gets a log warning, a counter and a decision row.
        self.shed_counts: dict[str, int] = {}   # kind -> total since start
        self._shed_ts: deque[float] = deque(maxlen=512)
        # anti-stall escape: after waiting this long behind a full best
        # machine, take the best machine that actually has a free slot now
        self.divert_wait_s = divert_wait_s
        # young-job early escape: a free machine up to this fraction slower
        # (total ETA) than the full machine's projected wait still wins the
        # job immediately, instead of making the job age into the divert
        # timer while other machines idle
        self.divert_slop = divert_slop
        self.waiting: list[Job] = []
        self._lock = asyncio.Lock()
        self.decisions: list[dict] = []        # recent routing reasons for dashboard
        self._dec_lock = asyncio.Lock()
        # shadow comparison pass (0.8.15): what each enabled naive policy
        # would have picked per dispatch, stamped on the decision row. Purely
        # observational - never a routing input. See wp/shadow.py.
        self._shadow = ShadowTracker()
        # completion observations (0.6.0 dashboard): one row per TERMINAL
        # request outcome (done / error / cancelled) with the facts the
        # windowed KPIs need - measured duration, output tokens, decode
        # window, cache report. The decisions ring above keeps up to 200
        # ROUTING rows (every attempt, with its ETA breakdown); this ring
        # keeps up to 1500 OUTCOME rows for the Overview window maths and
        # the per-backend decode sparkline. Runtime-only, never stored:
        # a restart starts the window empty.
        self.observations: deque = deque(maxlen=1500)
        # background wake (wake_faster_after): set by the Proxy
        self.waker = None
        self._misses: dict[str, tuple[int, float]] = {}
        self._waking: dict[str, asyncio.Task] = {}
        self._wake_blocked: dict[str, float] = {}

    # ---------- estimation ----------
    def _backend_eta(self, st: BackendState, job: Job, now: float | None = None) -> EtaBreakdown:
        now = now or time.time()
        b = st.backend
        br = EtaBreakdown(backend_id=b.id, total=INF)

        # capability filter: ONE filter, every path (capability_reason -
        # shared with the proxy's alias candidates and the no-capable 503
        # diagnostics, so a box excluded here is excluded everywhere)
        reason = capability_reason(st, job, self.learner)
        if reason:
            br.reason = reason
            return br
        # thermal hold (0.4.5): the guard latched this box hot; routing
        # skips it until a proven cool reading releases the latch. This is
        # a runtime gate, not the user's enabled flag - a manual disable
        # survives a cool-down and vice versa.
        if st.thermal_hold:
            t = f"{st.temp_c:.1f} C" if st.temp_c is not None else "temp unknown"
            br.reason = f"thermal hold ({t})"
            return br
        if b.id in job.avoid:
            br.reason = "avoided (already failed this request)"
            return br

        # machine state -> load wait
        stats = self.learner.get(b.id)
        # per-model cold prior (0.8.3): the wake being priced loads the
        # REQUEST's wire model, so its own learned time prices it best;
        # the backend scalar (blended across models) and the user seed
        # are the fallbacks.
        wire = st.client_models().get(job.model, job.model) if job.model else ""
        cold = ((self.learner.model_cold_s(b.id, wire) if wire else 0.0)
                or stats.cold_load_s or b.seed_cold_load_s)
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
            # Model residency (0.8.3): the engine is resident on a DIFFERENT
            # model than this request's wire id - serving it means evict +
            # cold-load, not the warm TTFT the state promises. Charge the
            # same cold prior the idle path uses. The phantom hedge above
            # wins when both apply: one charge, not two.
            if br.load_wait == 0.0 and needs_swap(st, job.model):
                br.load_wait = cold
                br.model_swap = True

        # queue residue: single/multi-slot engines process serially per slot.
        # Each active request has a predicted finish (dispatched_at + eta).
        # "Full" counts the engine's OWN busy report too (occupancy poll,
        # opt-in): a job that bypassed the gateway holds a slot just the
        # same, and pricing that residue as 0 is how a box busy with direct
        # traffic kept winning the sort while other machines idled.
        slots = max(st.eff("slots"), 1)
        occ = busy_now(st, self.config.settings.occupancy_interval_s)
        wp_busy = len(st.active)
        if max(wp_busy, occ) >= slots:
            live = [a for a in st.active if not a.done]
            eff = []
            for a in live:
                # A handle whose predicted finish has ALREADY passed but whose
                # job still runs is stale (the real fleet's contention episodes
                # do exactly this: a job predicted at 85 tok/s crawls at 5).
                # Pricing the stale residue as 0 would make a stuck machine
                # look "ready now" and pile the whole queue up behind it while
                # other machines idle; price the overrun so far instead.
                pred_finish = a.dispatched_at + a.eta_total_s
                eff.append(pred_finish if pred_finish >= now
                           else now + (now - pred_finish))
            if occ > wp_busy:
                # more engine-busy than Waypoint-in-flight: jobs nobody here
                # dispatched hold slots too. No handle, no predicted finish -
                # price them with the engine's own recent job durations
                # (median), or the router's default job size while the
                # engine has no evidence yet. Never 0: an unpriced queue
                # reads "ready now" and invites exactly that pile-up.
                decode_tps = stats.decode_tps or b.seed_decode_tps or 50.0
                dur = st.occ_median_s or (
                    self.config.settings.output_len_default / decode_tps)
                eff.append(now + dur)
            if eff:
                br.queue_wait = max(0.0, min(eff) - now)
        elif st.state == State.ONLINE_IDLE:
            # the waking request (if any) will occupy the slot; our load_wait covers it
            pass

        # prefill + cache discount (stickiness)
        # Token-ratio correction (storm fix 3): prefill_tps is learned in
        # ENGINE tokens (usage.prompt_tokens) while job.input_tokens is the
        # chars/4 estimate - on structured prompts (JSON tools/args) the
        # estimate undercounts and the window would be priced on work the
        # engine never sees, shortening every TTFT deadline. Scale by the
        # learned ratio. The >0 guard: the SELECT loader turns a NULL column
        # (hand-edited row) into 0, and a 0 ratio would zero the window and
        # make every box look instant.
        ratio = stats.token_ratio if stats.token_ratio > 0 else 1.0
        # Depth-aware prefill rate (fleet audit 2027-01-01): the bucket
        # matching THIS prompt's engine-scale size carries its own learned
        # rate, shrunk toward the global rate while bucket evidence is
        # thin; unseen depths fall back to the global rate and unlearned
        # boxes to the same seed/default chain as before. Keyed on the
        # ratio-scaled estimate because that is the token count the work
        # term below prices - a structured prompt must not land in a
        # shallower bucket than the work it will actually run.
        prefill_tps = (self.learner.prefill_tps_for(b.id, job.input_tokens * ratio)
                       or b.seed_prefill_tps or 1500.0)
        # 0.6.5: prefill_tps is learned NET of the fixed per-request floor
        # (residual attribution in wp/stats.py), so the floor is re-added
        # here: br.prefill stays the FULL undiscounted prefill (the 0.4.3
        # watchdog invariant - the TTFT deadline faces floor + work) and the
        # sticky discount applies to the WORK term only: a cache hit saves
        # re-processing tokens, never the fixed cost the engine pays on
        # every request. Discounting the floor too would double-credit it
        # (the rate already prices it) - the exact steady-state overpricing
        # 0.6.5 removes. floor = 0 (unlearned / legacy row) reproduces the
        # pre-0.6.5 formula exactly.
        floor_s = stats.prefill_floor_s
        work_s = job.input_tokens * ratio / prefill_tps
        br.prefill = floor_s + work_s
        if job.session_key and job.sticky_preferred == b.id:
            # This box already prefilled this conversation's prefix, so most
            # of the prefill WORK is skipped: cache_discount is the seconds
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
            br.cache_discount = work_s * (1 - remainder)
            br.cache_remainder = remainder

        # decode
        decode_tps = stats.decode_tps or b.seed_decode_tps or 50.0
        out_pred = max(job.output_pred, 1)
        br.decode = out_pred / decode_tps
        br.out_pred = out_pred

        br.total = br.load_wait + br.queue_wait + br.prefill + br.decode - br.cache_discount
        parts = []
        if br.load_wait:
            parts.append(f"model swap + cold load {br.load_wait:.0f}s"
                         if br.model_swap else
                         f"cold load {br.load_wait:.0f}s")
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

    def _full(self, st: BackendState) -> bool:
        """No slot to dispatch into: Waypoint's own in-flight count or the
        engine's busy report (traffic that bypassed the gateway), whichever
        is higher, has reached the slot count. max(), never the sum - the
        engine counts a Waypoint-dispatched job too, and adding both would
        double it. Stale or absent occupancy reads 0, so with the feature
        off this is exactly the old len(st.active) check."""
        return max(len(st.active),
                   busy_now(st, self.config.settings.occupancy_interval_s)
                   ) >= max(st.eff("slots"), 1)

    def _best_free_slot(self, job: Job) -> EtaBreakdown | None:
        """Best-ETA backend that has a free slot right now (divert escape)."""
        cands = []
        for br in self.score_all(job):
            if br.total == INF:
                continue
            if not self._full(self.states[br.backend_id]):
                cands.append(br)
        return min(cands, key=lambda br: br.total) if cands else None

    # ---------- background wake ----------
    def _consider_wake(self, job: Job, chosen: EtaBreakdown) -> None:
        """A request went to a slower box only because a faster one is cold:
        load the faster one in the background. The request never waits for it,
        and nothing fires without real traffic, so idle unload still works."""
        need = self.config.settings.wake_faster_after
        if need <= 0 or self.waker is None:
            return
        scores = [x for x in self.score_all(job)
                  if x.total < INF and not x.model_swap]
        if not scores:
            return
        best = min(scores, key=lambda x: x.prefill + x.decode)
        bid, now = best.backend_id, time.time()
        # only for a clearly faster box (25%+) that is actually cold
        if (bid == chosen.backend_id or best.load_wait <= 0
                or best.prefill + best.decode
                > 0.75 * (chosen.prefill + chosen.decode)):
            return
        st = self.states[bid]
        if st.state not in (State.ONLINE_IDLE, State.ONLINE_LOADED):
            return
        if bid in self._waking or now < self._wake_blocked.get(bid, 0.0):
            return
        window = st.eff("idle_unload_s") or 900.0
        count, last = self._misses.get(bid, (0, 0.0))
        count = count + 1 if now - last < window else 1
        self._misses[bid] = (count, now)
        if count >= need:
            del self._misses[bid]
            self._waking[bid] = asyncio.create_task(
                self._wake(bid, job.model, window))

    async def _wake(self, bid: str, model: str, window: float) -> None:
        ok = False
        logging.getLogger(__name__).info("background wake: %s", bid)
        try:
            ok = await self.waker(bid, model)
        except Exception:  # noqa: BLE001 - a failed wake must not hurt routing
            logging.getLogger(__name__).warning("wake of %s failed", bid,
                                                exc_info=True)
        finally:
            self._waking.pop(bid, None)
        st = self.states.get(bid)
        if ok and st is not None:
            st.last_busy = time.time()   # the engine's idle timer starts now
            await self._pump()
        else:
            self._wake_blocked[bid] = time.time() + window

    # ---------- dispatch queue ----------
    async def submit(self, job: Job) -> tuple[str, BackendState, InFlightHandle, EtaBreakdown]:
        """Block until the job is dispatched to a backend. Returns (backend_id, state, handle, breakdown).

        The wait is bounded by the ADAPTIVE deadline (_queue_deadline_s: floor
        max_queue_wait_s, scaled by the observed in-system times of the
        current regime, re-evaluated while the job waits) and by the stall
        detector (a fleet with no sign of life sheds waiters early). Either
        verdict raises QueueShed - a retryable refusal (429 + Retry-After at
        the proxy), never the old terminal 502.
        On cancellation (client disconnect) the job is removed from the queue
        and any slot grabbed in a dispatch race is released.
        """
        async with self._lock:
            job.queued_at = time.time()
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
                    # WAIT-FIRST (pinned by test_cancel_after_dispatch_repumps_
                    # queue): the event must be ENTERED even when it is already
                    # set, and the resume may be held - so no is_set() check
                    # may precede this call.
                    await asyncio.wait_for(job._event.wait(),
                                           timeout=self._wait_tick_s(job))
                except asyncio.TimeoutError:
                    pass    # poll wake: re-evaluate the event and the ROLLING
                            # deadline below - observations that arrived since
                            # the last wake may have extended it
                if job._event.is_set():
                    if job.backend_id:
                        st = self.states.get(job.backend_id)
                        if st is None:
                            # An admin DELETE can land between dispatch and this
                            # resume: states no longer holds the backend. Same
                            # verdict as the cancelled-dispatch path below -
                            # chat()'s (TimeoutError, RuntimeError) handler
                            # turns it into a clean 502 instead of a KeyError
                            # escaping past every guard.
                            raise RuntimeError(
                                f"backend {job.backend_id} was removed after dispatch")
                        return job.backend_id, st, job.handle, job.breakdown
                    raise RuntimeError("dispatch cancelled")
                # No dispatch: at most ONE shed verdict per iteration - and a
                # dispatch landing in the gap below WINS over the verdict
                # (looping back into the shed branch on a dispatched job
                # would spin). backend_id is set in the pump's synchronous
                # block together with event.set(), so "not in waiting" here
                # means dispatched or cancelled: either way the event is set
                # and the next iteration resolves it above.
                shed = self._shed_reason(job)
                if shed is not None:
                    async with self._lock:
                        if job in self.waiting:
                            self.waiting.remove(job)
                        else:
                            shed = None
                if shed is None:
                    continue
                kind, reason = shed
                retry_after = self._retry_after_s()
                await self._record_shed(job, kind, reason, retry_after)
                raise QueueShed(job.rid, reason, retry_after)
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

    # ---------- adaptive queue admission ----------
    # The fixed cap (0.4.x/0.5.0) was the saturation benchmark's drop
    # mechanism: under load the queue wait grows WITH the regime, and a fixed
    # cap kills exactly the jobs that waited longest - a terminal 502 at
    # ~120 s (25/96 and 38/96 drops in the 2026-12-23 heavy runs, every one
    # at total_s ~ 120.0). The deadline is now DERIVED from the fleet: the
    # p90 of the in-system times jobs of the current regime actually take,
    # times a margin, re-evaluated while the job waits. Floor =
    # max_queue_wait_s (fast fleets keep exactly the old behaviour);
    # ceiling knob for operators who want a hard bound.

    @staticmethod
    def _pctl(xs: list[float], p: float) -> float:
        xs = sorted(xs)
        k = (len(xs) - 1) * p
        f, c = math.floor(k), math.ceil(k)
        return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)

    def _queue_deadline_s(self) -> float:
        """Longest a waiter may stay in the queue, RIGHT NOW.

        p90 of the observed in-system lifetimes x margin: a shed forces the
        client to re-queue from scratch, so a waiter is never given up on
        sooner than a typical completed job of this fleet takes end to end.
        The deque is rolling (maxlen 64), so a regime change re-sizes the
        deadline; cold start (no observations) is the floor - no shedding
        regression before anything is known.
        """
        floor = self.max_queue_wait
        if not self._lifetimes:
            return floor
        dl = self._pctl(list(self._lifetimes), 0.90) * self.queue_deadline_margin
        if self.queue_ceiling_s > 0:
            dl = min(dl, self.queue_ceiling_s)
        return max(floor, dl)

    def _stall_limit_s(self) -> float:
        """How much total silence may last before waiters are shed early.
        Derived: 2x the observed p90 lifetime, never below 90 s - a healthy
        long prefill or a slow-but-steady drain must not read as a stall.
        Config knob overrides."""
        if self.stall_limit_s > 0:
            return self.stall_limit_s
        if not self._lifetimes:
            return max(self.max_queue_wait, 90.0)
        return max(2.0 * self._pctl(list(self._lifetimes), 0.90), 90.0)

    def _no_progress_s(self) -> float | None:
        """Seconds since the fleet showed ANY sign of work; None when there
        is nothing to judge (no live handles, no completions): then only the
        deadline governs.

        A live handle counts as progress until its expected-speech moment:
        last_tick / first_token (what happened), dispatched_at and
        first_token_expected_at (what the engine promised by). A healthy
        130 s prefill is silent but EXPECTED to be - it must not trip the
        stall, and a wedge whose promise lapses ages out from there. A
        phantom/orphan handle reads as stale exactly like a wedged one.
        Completions are progress too: the queue is draining.

        Gated on live handles: with NOTHING in flight there is no wedge to
        judge - a queue that could dispatch is dispatched by the pump, and a
        queue that cannot (every backend offline) is an availability problem
        the deadline owns alone."""
        live = False
        best: float | None = None
        for st in self.states.values():
            for h in st.active:
                if h.done:
                    continue
                live = True
                cands = [c for c in (h.dispatched_at, h.first_token_expected_at,
                                     h.last_tick, h.first_token_at)
                         if c is not None]
                if cands:
                    m = max(cands)
                    best = m if best is None else max(best, m)
        if not live:
            return None
        if self._finish_ts:
            f = self._finish_ts[-1]
            best = f if best is None else max(best, f)
        return None if best is None else time.time() - best

    def _shed_reason(self, job: Job) -> tuple[str, str] | None:
        """(kind, message) for why this waiter should give up RIGHT NOW, if
        it should. None = keep waiting. Called on every wake (poll tick,
        deadline, spurious) - never from an admission-time snapshot:
        observations that arrive later extend the deadline under the
        waiter's feet. The kind ("stall" / "deadline") feeds the shed
        counters; the message is the human-readable reason."""
        stall = self._no_progress_s()
        if stall is not None and stall > self._stall_limit_s():
            return ("stall",
                    f"fleet showed no progress for {stall:.0f}s "
                    f"(stall limit {self._stall_limit_s():.0f}s)")
        waited = time.time() - job.queued_at
        deadline = self._queue_deadline_s()
        if waited > deadline:
            return ("deadline",
                    f"waited {waited:.0f}s > adaptive deadline {deadline:.0f}s "
                    f"(floor {self.max_queue_wait:.0f}s, p90 lifetime x "
                    f"{self.queue_deadline_margin})")
        return None

    def _retry_after_s(self) -> float:
        """Drain-based Retry-After hint for a shed: how long the current
        backlog needs at the observed completion rate, clamped to [5, 120] s.
        No completions in the last minute: the backlog is not draining by
        itself - ask for the top of the range."""
        depth = len(self.waiting)
        if depth <= 0:
            return 5.0
        now = time.time()
        recent = [t for t in self._finish_ts if now - t <= 60.0]
        if not recent:
            return 120.0
        return min(120.0, max(5.0, depth / (len(recent) / 60.0)))

    def _wait_tick_s(self, job: Job) -> float:
        """Sleep until the sooner of the poll tick (re-check the ROLLING
        deadline as new completions arrive) and the deadline itself (shed
        exactly at it, not a tick late)."""
        remaining = self._queue_deadline_s() - (time.time() - job.queued_at)
        return max(0.05, min(self._poll_tick_s, remaining))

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
                    if self._full(st):
                        # Best-ETA backend is full - by its own in-flight
                        # count or by the engine's busy report (direct
                        # traffic counts the same). An old job escapes to
                        # the best backend that actually has a free slot
                        # NOW: without this, a machine stuck on an overrun
                        # job keeps winning the sort with a near-zero
                        # residue while other machines idle and the queue
                        # runs to its cap.
                        # A young job keeps its place (the queue residue is
                        # honestly priced into its ETA) - unless a free
                        # machine can run it within divert_slop of the full
                        # machine's projected wait. N concurrent agents all
                        # price the same fast box lowest and pile onto its
                        # single slot, so without the early escape every
                        # waiter sits the full divert_wait_s before the
                        # first one moves: TTFT collapses under a burst
                        # while other machines idle. The slop keeps the
                        # escape honest - it fires only when the idle
                        # machine is clearly competitive, never for a
                        # marginally slower one.
                        alt = self._best_free_slot(job)
                        if alt is None:
                            continue    # nothing free anywhere; keep waiting
                        if (job.age_s < self.divert_wait_s
                                and alt.total > br.total * (1.0 + self.divert_slop)):
                            continue    # free machines clearly worse; hold place
                        br = alt
                        st = self.states[br.backend_id]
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
                    self._consider_wake(job, br)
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
            self._observe_completion(job, outcome)
            self.release_slot(job)
            await self._stamp_actual(job, outcome)
            self._record_outcome(job, outcome)
        await self.on_event("slot_freed")

    def _observe_completion(self, job: Job, outcome: str | None = None) -> None:
        """Feed the adaptive deadline. Every slot-freeing finish marks the
        drain clock (Retry-After); the in-system lifetime (queue entry ->
        done) is recorded ONLY for jobs that ran to completion: outcome
        "done" (non-stream success, stream normal end), or a stream that
        spoke its first token and closed with the verdict still open
        (the defensive _PostOutputError path - it spoke, so it ran).
        A censored sample - cancelled, upstream error, pre-output failover -
        never ran to completion and would teach the deadline from a
        truncated distribution. Lifetime is measured from queued_at (the
        client-visible in-system window) or, for never-queued dispatches
        (the alias path), from dispatch."""
        now = time.time()
        self._finish_ts.append(now)
        if not job.handle:
            return
        completed = (outcome == "done"
                     or (outcome is None and job.handle.first_token_at))
        if not completed:
            return
        start = job.queued_at if job.queued_at > 0 else job.handle.dispatched_at
        life = now - start
        if life > 0:
            self._lifetimes.append(life)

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
            self._record_outcome(job, "cancelled")
        except Exception:  # noqa: BLE001 - cosmetic stamp, never block teardown
            pass

    def _record_outcome(self, job: Job, outcome: str | None) -> None:
        """Append this job's TERMINAL observation to the dashboard ring
        (0.6.0). Which outcomes earn a row:
          "done"                        - completed, client got its 200
          "upstream_error" / "cancelled" - stream died or client walked away
          None WITH a first token       - died after output started (the
                                          defensive mid-stream path)
        Everything else is skipped on purpose: a pre-output failover
        re-queues the same job (its terminal 502 is recorded by the proxy's
        exhausted-retries path instead), and a 3xx/4xx relay is upstream
        semantics, not a fleet event. Never raises: dashboard data must not
        be able to break request teardown."""
        try:
            handle = job.handle
            if outcome is None:
                if not (handle and handle.first_token_at):
                    return
                outcome = "error"
            kind = {"done": "done", "cancelled": "cancelled"}.get(outcome, "error")
            now = time.time()
            extra = (getattr(handle, "obs", None) or {}) if handle else {}
            dispatch = handle.dispatched_at if handle else None
            self.observations.append({
                "ts": now, "rid": job.rid, "model": job.model,
                "backend": job.backend_id, "kind": kind,
                "actual_s": round(now - dispatch, 2) if dispatch else None,
                "ttft_s": (round(handle.first_token_at - dispatch, 2)
                           if handle and handle.first_token_at and dispatch
                           else None),
                "eta_s": round(handle.eta_total_s, 2) if handle else None,
                "waited_s": (round(dispatch - job.queued_at, 2)
                             if handle and dispatch and job.queued_at > 0
                             else 0.0),
                "tokens_out": extra.get("tokens_out"),
                "decode_s": extra.get("decode_s"),
                "cached_tokens": extra.get("cached_tokens"),
            })
        except Exception:  # noqa: BLE001 - cosmetic ring, never block teardown
            log.debug("observation record failed", exc_info=True)

    def record_outcome_error(self, rid: str, model: str,
                             backend_id: str | None) -> None:
        """Terminal client-visible failure finish() never sees: the retry
        loop exhausted, so the proxy answers 502 after the last attempt's
        finish() already ran with the job's handle detached. Append-only,
        never raises."""
        try:
            self.observations.append({
                "ts": time.time(), "rid": rid, "model": model,
                "backend": backend_id, "kind": "error",
                "actual_s": None, "ttft_s": None, "eta_s": None,
                "waited_s": None, "tokens_out": None, "decode_s": None,
                "cached_tokens": None,
            })
        except Exception:  # noqa: BLE001 - cosmetic ring, never block serving
            log.debug("observation record failed", exc_info=True)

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
        # shadow comparison (0.8.15): the same candidate set the live router
        # scored (alts keys, config order), evaluated AFTER the pick is made -
        # never a routing input. Off when the list is empty or holds no known
        # policy: the row then carries no shadow field at all.
        settings = self.config.settings
        shadow = self._shadow.compare(
            list(alts or {}), br.backend_id,
            settings.shadow_strategies, settings.best_order,
            lambda bid: self.states[bid].backend.quality)
        async with self._dec_lock:
            row = {
                "ts": time.time(), "rid": job.rid, "model": job.model,
                "backend": br.backend_id, "eta_s": round(br.total, 2),
                "reason": reason, "waited_s": round(job.age_s, 2),
                "parts": self._parts(br),
                "alternatives": alts or {},
            }
            if shadow:
                row["shadow"] = shadow
            self.decisions.append(row)
            if len(self.decisions) > 200:
                self.decisions = self.decisions[-200:]

    async def _record_shed(self, job: Job, kind: str, reason: str,
                           retry_after_s: float) -> None:
        """Make the shed visible OUTSIDE the 429 it produces (0.5.2):
        a gateway-log warning, the kind counter, and a decision-log row the
        dashboard renders as a shed. A shed never reached a backend, so the
        row carries backend=None and no ETA breakdown - it is the record of
        a request the queue REFUSED, not of one it routed."""
        self.shed_counts[kind] = self.shed_counts.get(kind, 0) + 1
        self._shed_ts.append(time.time())
        waited = time.time() - job.queued_at
        log.warning("shed %s (%s): waited %.0fs, retry after %.0fs - %s",
                    job.rid, kind, waited, retry_after_s, reason)
        async with self._dec_lock:
            self.decisions.append({
                "ts": time.time(), "rid": job.rid, "model": job.model,
                "backend": None, "shed": True, "shed_kind": kind,
                "eta_s": None, "reason": reason,
                "waited_s": round(waited, 2),
                "retry_after_s": round(retry_after_s, 1),
                "parts": {}, "alternatives": {},
            })
            if len(self.decisions) > 200:
                self.decisions = self.decisions[-200:]

    async def record_no_capable(self, job: Job, reason: str) -> None:
        """A request NO backend could serve (0.7.2): the bare 503 used to
        be invisible - no log line, no counter, no decision row, so a
        fleet-wide window mismatch left no trace. This gives the refusal
        the observability a shed gets, minus the retry-after: a no-capable
        refusal is not queue saturation, the client must CHANGE the
        request (compact, pick another model), not just retry it."""
        self.shed_counts["no-capable"] = self.shed_counts.get("no-capable", 0) + 1
        self._shed_ts.append(time.time())
        log.warning("no-capable (%s): %s", job.rid, reason)
        async with self._dec_lock:
            self.decisions.append({
                "ts": time.time(), "rid": job.rid, "model": job.model,
                "backend": None, "shed": True, "shed_kind": "no-capable",
                "eta_s": None, "reason": reason,
                "waited_s": 0.0,
                "retry_after_s": None,
                "parts": {}, "alternatives": {},
            })
            if len(self.decisions) > 200:
                self.decisions = self.decisions[-200:]

    def shed_summary(self) -> dict:
        """Shed counters for /_status: totals by kind since start, plus the
        recent rate (sheds in the last 5 min) and the last shed timestamp."""
        now = time.time()
        recent = [t for t in self._shed_ts if now - t <= 300.0]
        return {"total": sum(self.shed_counts.values()),
                "by_kind": dict(self.shed_counts),
                "last_5m": len(recent),
                "last_shed_ts": (self._shed_ts[-1] if self._shed_ts else None)}

    def shadow_summary(self) -> dict:
        """Rolling shadow comparison for the dashboard (0.8.15): per enabled
        policy, what it would have picked vs what routing actually chose.
        Reads the CURRENT settings, so a hot config edit takes effect on the
        next summary without restarting the window."""
        return self._shadow.summary(self.config.settings.shadow_strategies)

    # ---------- dashboard window data (0.6.0) ----------
    def kpi_window(self, window_s: float = 300.0) -> dict:
        """Overview KPI tiles over the trailing window: pure reads of the
        observation ring and the live queue - nothing here feeds routing.
        Percentiles reuse _pctl (the queue deadline's interpolating
        percentile); empty windows yield None, never zeroes, so the
        dashboard can tell "no data" from "measured zero"."""
        now = time.time()
        cutoff = now - window_s
        obs = [o for o in self.observations if o["ts"] >= cutoff]
        done = [o for o in obs if o["kind"] == "done"]
        errors = [o for o in obs if o["kind"] == "error"]
        cancelled = [o for o in obs if o["kind"] == "cancelled"]
        durs = [o["actual_s"] for o in done if o["actual_s"] is not None]
        toks = sum(o["tokens_out"] or 0 for o in done)
        dec_s = sum(o["decode_s"] or 0.0 for o in done
                    if o["tokens_out"] and o["decode_s"])
        # actual / predicted, per completed request: the median read is the
        # honest "how far off are the ETAs" number (a single 10x outlier
        # must not drag the tile).
        ratios = [o["actual_s"] / o["eta_s"] for o in done
                  if o["actual_s"] is not None and o["eta_s"]]
        # cache hit: share of completions whose engine REPORTED cache state
        # and hit something. Engines that never report stay out (None would
        # be a lie in both directions).
        cache_obs = [o for o in done if o["cached_tokens"] is not None]
        waits = [o["waited_s"] for o in obs if o["waited_s"] is not None]
        return {
            "window_s": window_s,
            "requests": len(obs),
            "requests_per_min": round(len(obs) * 60.0 / window_s, 1),
            "p50_s": round(self._pctl(durs, 0.50), 2) if durs else None,
            "p95_s": round(self._pctl(durs, 0.95), 2) if durs else None,
            "tokens_per_s": round(toks / dec_s, 1) if dec_s > 0 else None,
            "eta_ratio": round(self._pctl(ratios, 0.5), 2) if ratios else None,
            "cache_hit_pct": (round(100.0 * sum(1 for o in cache_obs
                                                if (o["cached_tokens"] or 0) > 0)
                                    / len(cache_obs)) if cache_obs else None),
            "errors": len(errors),
            "error_pct": round(100.0 * len(errors) / len(obs)) if obs else None,
            "cancelled": len(cancelled),
            "queue": {"waiting": len(self.waiting),
                      "avg_wait_s": (round(sum(waits) / len(waits), 2)
                                     if waits else None),
                      "max_wait_s": round(max(waits), 2) if waits else None},
        }

    def decode_sparks(self, window_s: float = 3600.0,
                      buckets: int = 60) -> dict[str, list]:
        """Per-backend decode-rate series for the Overview sparklines:
        observed tokens/decode-second samples bucketed by time and averaged,
        so the SVG gets at most `buckets` points no matter how busy the
        fleet is. Buckets hold the MEAN rate of their samples (a burst of
        fast short requests lights its bucket up); empty buckets are
        omitted - the sparkline draws gaps, not invented zeros."""
        now = time.time()
        cutoff = now - window_s
        width = window_s / buckets
        acc: dict = {}
        for o in self.observations:
            if o["ts"] < cutoff or not o["backend"]:
                continue
            if not (o["tokens_out"] and o["decode_s"]):
                continue
            rate = o["tokens_out"] / o["decode_s"]
            idx = min(int((o["ts"] - cutoff) / width), buckets - 1)
            acc.setdefault((o["backend"], idx), []).append(rate)
        out: dict[str, list] = {}
        for (bid, idx), rates in sorted(acc.items()):
            bucket_mid = cutoff + (idx + 0.5) * width
            out.setdefault(bid, []).append(
                [round(bucket_mid), round(sum(rates) / len(rates), 1)])
        for series in out.values():
            series.sort()
        return out