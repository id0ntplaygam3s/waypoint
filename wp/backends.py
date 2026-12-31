"""Backend registry + non-waking prober.

States:
  ONLINE_LOADED  - reachable, engine loaded, can serve immediately
  ONLINE_IDLE    - reachable, engine unloaded; first request pays cold load
  ONLINE_LOADING - engine mid-load (someone else's request is waking it)
  OFFLINE        - probe_fail_strikes consecutive probe failures or passive failure

Probing discipline (mission rules):
  - only GET on the engine's /health endpoint (verified non-waking on the
    real boxes and against stock llama.cpp b13595: answers instantly, never
    loads the model, does not reset the idle-unload timer - see README
    "Tested engines")
  - adaptive pace: a backend that is busy (in-flight requests), suspect
    (failures > 0), unknown or mid-transition is probed at the fast cadence,
    so the <=2 s dead-detection rule binds exactly where it matters; a quiet
    backend (online + healthy + nothing in flight) is polled at the slow
    idle_interval instead - that is where the 24/7 chatter reduction comes
    from. Passive failures (a real request dying at connect level) still mark
    a backend offline immediately, so a dead idle box costs at most one
    transparently-failed-over request.
  - probes have a short timeout so a dead/black-holed machine is detected in
    <= probe_interval + probe_timeout seconds at the fast pace (target: <= 2 s)
  - any real request that fails at connect level marks the backend offline
    immediately (faster than waiting for the next probe)
"""
from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from enum import Enum

import httpx

from .config import AUTO_FIELDS, Backend

# ignore idle->loaded observations faster than this: state flaps, not wakes
MIN_WAKE_OBS_S = 0.25


class State(str, Enum):
    UNKNOWN = "unknown"
    ONLINE_LOADED = "online_loaded"
    ONLINE_IDLE = "online_idle"
    ONLINE_LOADING = "online_loading"
    OFFLINE = "offline"
    DISABLED = "disabled"


@dataclass
class BackendState:
    backend: Backend
    state: State = State.UNKNOWN
    failures: int = 0                 # consecutive probe failures
    last_probe: float = 0.0
    last_latency_ms: float = 0.0
    last_error: str = ""
    active: list = field(default_factory=list)   # list of InFlightHandle (proxy.py)
    last_change: float = field(default_factory=time.time)
    # wall time of the last request dispatched to / finished on this backend:
    # the engine's idle-unload timer restarts with each request, so the
    # dashboard derives "unloads in ~X" from this. Runtime-only.
    last_busy: float | None = None
    # Display facts from /health the router does not act on (model id,
    # family, load time, ...). Routing-relevant engine facts go through the
    # detected store instead - see eff().
    observed: dict = field(default_factory=dict)
    # Live detected-facts dict for this backend (wp.discovery.Detected.facts_for
    # hands out the store's own dict, so updates are visible immediately):
    # engine-reported AUTO_FIELDS values, or None when no discovery store is
    # wired (unit tests, benchmark scripts). Read by eff().
    detected: dict | None = None
    # GPU thermal guard runtime state (wp/thermal.py, 0.4.5). Runtime-only:
    # temp_c is the last reading (None = never/unreadable), thermal_hold is
    # the hysteresis latch the router respects, temp_seen is when temp_c was
    # read (wall time; the dashboard shows the age). On multi-GPU boxes
    # temp_c is the HOTTEST card - the guard must key on the worst case.
    temp_c: float | None = None
    thermal_hold: bool = False
    temp_seen: float | None = None
    # Hardware facts from the same /metrics poll (wp/thermal.py, 0.6.9).
    # Runtime-only, dashboard display; the router does not act on them.
    # gpus_detail: per-card list [{"index", "temp_c", "util_pct",
    # "vram_used", "vram_total", "power_w", "pcie_gen_max", "pcie_width",
    # "pcie_rx_mb", "pcie_tx_mb"}] from the engine's hardware.gpus array
    # (Strata 0.2.x / Basalt shape), None on flat-shape engines.
    # cpu_pct: system-wide CPU utilization %; ram_used/ram_total: host
    # memory in bytes (both shapes report these); vram_used/vram_total and
    # power_w: bytes/watts summed over cards; gpu_util: mean card utilization;
    # gpu_count from hardware_static, None when unreported. All None when the
    # engine reports no such field.
    gpus_detail: list | None = None
    cpu_pct: float | None = None
    ram_used: int | None = None
    ram_total: int | None = None
    gpu_util: float | None = None
    vram_used: int | None = None
    vram_total: int | None = None
    power_w: float | None = None
    gpu_count: int | None = None
    # PCIe link facts from the same poll (wp/thermal.py, 0.8.13): the
    # generation CEILING and lane width of the SLOWEST card (current gen
    # idles down between requests; the ceiling is the stable display
    # figure), rx/tx throughput summed over cards. Per-card detail rides
    # in gpus_detail. None when the engine reports no such field.
    pcie_gen_max: int | None = None
    pcie_width: int | None = None
    pcie_rx_mb: float | None = None
    pcie_tx_mb: float | None = None
    # Engine-reported occupancy runtime state (wp/occupancy.py). Runtime-only:
    # occ_busy is the last reading's busy-slot count (processing + queued,
    # traffic that bypassed the gateway included), occ_state the raw engine
    # state string, occ_seen when occ_busy was read (wall time; None = never
    # read), occ_median_s the median duration of the engine's recent
    # completed jobs. occ_busy is only actionable through occupancy.busy_now(),
    # which gates on reading age - a stale reading counts as no reading.
    occ_busy: int = 0
    occ_state: str | None = None
    occ_seen: float | None = None
    occ_median_s: float | None = None
    # Validated fields of the engine's CURRENT job from the same /metrics
    # poll (occupancy._parse_progress): phase, queued, elapsed_s, tok_s,
    # generated, max_tokens, prompt_*. Dashboard progress-strip material -
    # runtime-only, the router never reads it. None when the engine
    # reports no active work; serve it through occupancy.live_now(),
    # which gates on reading age like busy_now() does.
    occ_live: dict | None = None
    # Model residency (0.8.3): engines that report load state in /health
    # (a "loaded" key) also name the resident model ("model"). The router
    # charges a cold load when a request's wire model differs from the
    # resident one - the engine must evict and reload, not answer warm.
    # residency_known stays False for engines with no load-state signal
    # (stock llama.cpp), which keep warm pricing. Runtime-only.
    residency_known: bool = False
    loaded_model: str | None = None

    @property
    def id(self) -> str:
        return self.backend.id

    def eff(self, key: str):
        """Effective value for `key`: manual > detected > default.

        manual  - pinned in config.json or set through the dashboard:
                  always wins, detection never overrides it.
        detected - the engine's own report (prober /health feed + the slow
                  metadata poller), stored in wp.discovery.Detected.
        default - the Backend dataclass default (0/False/1/[] = unknown).

        Non-AUTO fields (tools, seeds, quality, ...) are manual-only and
        simply pass through. Replaces the old cap(), where the engine report
        beat the config: since 0.3.5 a config value is a deliberate choice
        and detection only ever fills fields left on auto."""
        b = self.backend
        if key not in AUTO_FIELDS:
            return getattr(b, key)
        if b.is_manual(key):
            return getattr(b, key)
        if self.detected is not None:
            v = self.detected.get(key)
            if v is not None:
                return v
        return getattr(b, key)

    def client_models(self) -> dict:
        """Client-facing model names this backend serves (serves map wins;
        otherwise the models list resolved manual > detected > default)."""
        return self.backend.client_models(self.detected)

    @property
    def usable(self) -> bool:
        return self.state in (State.ONLINE_LOADED, State.ONLINE_IDLE, State.ONLINE_LOADING)


def needs_swap(st: BackendState, model: str) -> bool:
    """True when st's engine is resident on a DIFFERENT model than the
    request's wire id for `model` (0.8.3).

    Comparison is on WIRE ids: `model` is the client-facing name and the
    serves map may rename it (the live fleet's engines name the same model
    differently). Conservative by construction: engines without load-state
    reporting (residency_known False) or that do not name the resident
    model keep warm pricing."""
    if not model or not st.residency_known or not st.loaded_model:
        return False
    return st.loaded_model != st.client_models().get(model, model)


class InFlightHandle:
    """Bookkeeping for one dispatched request, used for queue-residue ETA."""

    def __init__(self, rid: str, dispatched_at: float, eta_total_s: float,
                 first_token_expected_at: float | None = None):
        self.rid = rid
        self.dispatched_at = dispatched_at
        self.eta_total_s = eta_total_s
        self.first_token_expected_at = first_token_expected_at
        self.first_token_at: float | None = None
        self.tokens_out: int = 0
        self.done: bool = False
        # Dashboard observation extras (0.6.0): the proxy stashes the
        # completion facts only it knows (token counts, decode window,
        # cache report) here; router.finish() picks them up for the
        # terminal observation row. None until a success records them.
        self.obs: dict | None = None
        # last sign of life: the proxy ticks this on every chunk it reads.
        # The zombie reaper ages handles from here, so a stream that is still
        # producing output is never mistaken for an orphan - httpx bounds
        # idle gaps, not total stream time.
        self.last_tick: float | None = None


class Prober:
    def __init__(self, states: dict[str, BackendState], *,
                 interval: float = 0.75, timeout: float = 0.9, strikes: int = 2,
                 idle_interval: float = 0.0, on_event=None, on_cold_load=None,
                 detected=None):
        self.states = states
        self.interval = interval
        self.timeout = timeout
        self.strikes = strikes
        # a dead box is re-probed every interval, so an outage of hours would
        # otherwise stack up five-figure "consecutive failures" that mean
        # nothing (routing only compares against strikes, downtime length is
        # the events log's job). Cap the counter; always above strikes so the
        # offline threshold can never be masked by the cap.
        self.fail_cap = max(99, strikes + 1)
        # adaptive pace: quiet (idle + healthy) backends are polled at
        # idle_interval instead of interval; 0 (or <= interval) disables it
        self.idle_interval = idle_interval
        self.on_event = on_event          # callback(backend_id, old_state, new_state); sync or async
        self.on_cold_load = on_cold_load  # callback(backend_id, load_s, model): timed wake observation
        # optional wp.discovery.Detected store: routing-relevant /health facts
        # (max_context, vision, idle_unload_s) also land there, so the fast
        # health feed doubles as a discovery source for free
        self._detected = detected
        self._task: asyncio.Task | None = None
        self._client: httpx.AsyncClient | None = None
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()      # nudge: re-scan deadlines now (hot add/remove)
        self._next: dict[str, float] = {}  # backend id -> next probe deadline (monotonic)
        self._bg: set = set()             # keep refs to fire-and-forget tasks
        self._idle_at: dict[str, float] = {}  # backend id -> monotonic time of last IDLE observation

    def start(self) -> None:
        # trust_env=False: probes must go LAN-direct, never via ambient proxies
        self._client = httpx.AsyncClient(timeout=self.timeout, trust_env=False)
        self._task = asyncio.create_task(self._loop())

    def wake(self) -> None:
        """Interrupt the current sleep so states changes (hot add/remove) take
        effect immediately instead of waiting out a slow deadline."""
        self._wake.set()

    def reconfigure(self, *, interval: float | None = None,
                    timeout: float | None = None, strikes: int | None = None,
                    idle_interval: float | None = None) -> None:
        """Apply new knob values from a config reload (0.8.0). The loop reads
        interval/idle_interval live every cycle; what needs touching is the
        derived state: the client's timeout and the failure cap. A cadence
        change also clears the existing probe deadlines - they were paced
        with the old values - and wakes the loop, so the new pace binds now
        instead of at the next horizon."""
        if interval is not None:
            self.interval = interval
        if idle_interval is not None:
            self.idle_interval = idle_interval
        if timeout is not None:
            self.timeout = timeout
            if self._client is not None:
                self._client.timeout = httpx.Timeout(timeout)
        if strikes is not None:
            self.strikes = strikes
            self.fail_cap = max(99, strikes + 1)
        if (interval is not None or idle_interval is not None) and self._next:
            self._next.clear()
            self.wake()

    async def stop(self) -> None:
        self._stop.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if self._client:
            await self._client.aclose()

    async def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            now = time.monotonic()
            # prune removed backends; newly added ones are due immediately
            for bid in list(self._next):
                if bid not in self.states:
                    del self._next[bid]
            for bid in self.states:
                self._next.setdefault(bid, 0.0)
            due = [bid for bid, dl in self._next.items() if dl <= now]
            if due:
                cycle_start = now
                await asyncio.gather(*(self._probe(bid) for bid in due),
                                      return_exceptions=True)
                for bid in due:
                    # deadline measured from probe START: a slow/timeout probe
                    # must not stretch the cadence (detection bound at fast
                    # pace: (strikes-1)*interval + timeout, <= 2 s rule)
                    st = self.states.get(bid)
                    if st is None:
                        continue   # deleted while probes were in flight
                    self._next[bid] = cycle_start + self._pace_for(st)
            horizon = min(self._next.values(), default=now + self.interval)
            delay = max(0.0, horizon - time.monotonic())
            if delay <= 0:
                continue
            stop_t = asyncio.ensure_future(self._stop.wait())
            wake_t = asyncio.ensure_future(self._wake.wait())
            try:
                await asyncio.wait({stop_t, wake_t}, timeout=delay)
            finally:
                for t in (stop_t, wake_t):
                    if not t.done():
                        t.cancel()

    def _pace_for(self, st: BackendState) -> float:
        """Fast cadence when a backend needs attention; slow when quiet.

        Quiet = online + healthy + nothing in flight + no strikes accumulating.
        Everything else (busy, suspect, unconfirmed, transitioning, offline
        recovery) keeps the fast cadence, so the <=2 s dead-detection rule
        binds exactly where it matters.
        """
        if self.idle_interval <= self.interval:
            return self.interval
        if st.active:
            return self.interval
        if st.failures > 0:
            return self.interval
        if st.state in (State.UNKNOWN, State.ONLINE_LOADING, State.OFFLINE):
            return self.interval
        return self.idle_interval

    async def _probe(self, backend_id: str) -> None:
        st = self.states.get(backend_id)
        if st is None:
            return   # deleted while earlier probes in the cycle were running
        if not st.backend.enabled:
            # Disabled is a fact, not an inference: report it instead of
            # leaving the last live state on the dashboard (a box switched
            # off while unhealthy would otherwise keep showing "offline").
            # While disabled the engine is unobserved, so any IDLE stamp
            # predating the disablement must not time a wake across it.
            self._idle_at.pop(st.id, None)
            self._set_state(st, State.DISABLED)
            return
        url = st.backend.effective_health_url()
        t0 = time.time()
        try:
            assert self._client is not None
            r = await self._client.get(url)
            st.last_latency_ms = round((time.time() - t0) * 1000, 1)
            if r.status_code != 200:
                raise ValueError(f"health HTTP {r.status_code}")
            body = r.json()
            st.failures = 0
            st.last_error = ""
            self._note_health(st, body)
            new = self._state_from_health(body)
            self._note_load_window(st, new)
            self._set_state(st, new)
        except Exception as e:  # noqa: BLE001 - any probe failure counts
            st.last_latency_ms = round((time.time() - t0) * 1000, 1)
            st.failures = min(st.failures + 1, self.fail_cap)
            st.last_error = f"{type(e).__name__}: {e}"[:200]
            # A failed probe breaks wake-window continuity: the engine may
            # have drained and reloaded unseen during the gap, so a later
            # LOADED observation must not time across it. Conservative by
            # construction - lose at most one wake sample, never record a
            # gap that spans an outage.
            self._idle_at.pop(st.id, None)
            if st.failures >= self.strikes:
                self._set_state(st, State.OFFLINE)

    @staticmethod
    def _state_from_health(body: dict) -> State:
        if body.get("loading"):
            return State.ONLINE_LOADING
        if "loaded" in body:
            return State.ONLINE_LOADED if body["loaded"] else State.ONLINE_IDLE
        # No load-state reporting at all (stock llama.cpp answers plain
        # {"status":"ok"} - verified against b13595): such engines keep the
        # model resident by default, so treat them as loaded. Reporting them
        # idle forever would charge a phantom cold load on every dispatch.
        # An engine that genuinely unloads on idle reports its state here
        # (that is the contract); an engine that cannot (llama.cpp's opt-in
        # --sleep-idle-seconds) gives /health no signal either, so its wakes
        # are unpredictable - the README says so.
        return State.ONLINE_LOADED

    def _set_state(self, st: BackendState, new: State) -> None:
        if st.state != new:
            old = st.state
            st.state = new
            st.last_change = time.time()
            if self.on_event:
                result = self.on_event(st.id, old, new)
                if inspect.isawaitable(result):
                    # deliver async callbacks as tasks (keep a ref so they are
                    # not garbage-collected mid-flight)
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        result.close()
                        return
                    task = loop.create_task(_log_task(result))
                    self._bg.add(task)
                    task.add_done_callback(self._bg.discard)

    def _note_load_window(self, st: BackendState, new: State) -> None:
        """Cold-load teacher: time idle->loaded transitions seen by probes.

        The wake began somewhere between the last IDLE observation and the
        probe that saw LOADING/LOADED, so the measurement over-estimates the
        true load time by at most one probe interval - it never under-states
        it. This feeds cold-load learning for wakes waypoint did not dispatch
        itself (external client, scheduler, someone using the box directly),
        which the proxy-side attribution cannot see.

        The window is only valid while probes keep observing the engine.
        Invalidation lives where gaps actually occur - the probe-failure and
        disabled paths in _probe() pop the stamp - because this method only
        ever runs on probe success, and _state_from_health() can never
        return OFFLINE/UNKNOWN here.
        """
        now = time.monotonic()
        if new == State.ONLINE_IDLE:
            self._idle_at[st.id] = now
        elif new == State.ONLINE_LOADED and self.on_cold_load:
            t_idle = self._idle_at.pop(st.id, None)
            # in-flight handles mean waypoint dispatched this wake itself;
            # the proxy attributes it precisely from request timing, so skip
            # it here rather than double-count the same event
            if t_idle is not None and not st.active:
                load_s = now - t_idle
                if load_s >= MIN_WAKE_OBS_S:
                    # model = the wire id the engine now reports resident
                    # ("" when it does not name it): the learner attributes
                    # the wake per-model when it can (0.8.3)
                    self.on_cold_load(st.id, round(load_s, 2),
                                      st.loaded_model or "")

    # ---------- config sync (engine-reported facts) ----------
    @staticmethod
    def _num(v):
        """float for real numbers; None otherwise (bools are not numbers)."""
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def _note_health(self, st: BackendState, body: dict) -> None:
        """Ingest engine-reported facts from a /health answer.

        Display facts (model id, family, load time, ...) go to st.observed.
        Routing-relevant AUTO fields (max_context, vision, idle_unload_s)
        ALSO go to the detected store when one is wired, so the fast health
        feed doubles as a discovery source: swap the model or shrink the
        context window on a box and routing follows within one probe - no
        config edit needed, and the fact is persisted like any detection.
        Only keys the engine actually reports are recorded, so an engine
        that exposes less simply keeps its manual/default values."""
        obs = st.observed
        for key in ("model", "family", "service"):
            v = body.get(key)
            if isinstance(v, str) and v:
                obs[key] = v
        # residency (0.8.3): engines that report load state get the flag;
        # loaded_model tracks the wire id of the resident model (None when
        # unloaded, or when the engine does not name it). The router prices
        # a model swap as a cold load - see needs_swap().
        if "loaded" in body:
            st.residency_known = True
            m = body.get("model")
            st.loaded_model = (m if body.get("loaded")
                               and isinstance(m, str) and m else None)
        mc = self._num(body.get("max_context"))
        if mc is not None and mc > 0:
            obs["max_context"] = int(mc)
        if isinstance(body.get("images"), bool):
            obs["vision"] = body["images"]
        if isinstance(body.get("image_generation"), bool):
            obs["image_gen"] = body["image_generation"]
        # idle-unload window: a directly-reported field wins; otherwise infer
        # from the engine's own unload_after_s minus its model-load time
        iu = self._num(body.get("idle_unload", body.get("idle_unload_s")))
        if iu is not None and iu > 0:
            obs["idle_unload_s"] = iu
        else:
            ua = self._num(body.get("unload_after_s"))
            lt = self._num(body.get("load_time_s"))
            if ua is not None and lt is not None and ua - lt > 0:
                obs["idle_unload_s"] = ua - lt
        lt = self._num(body.get("load_time_s"))
        if lt is not None and lt > 0:
            obs["load_time_s"] = lt
        # the routing-relevant subset also feeds the detected store
        if self._detected is not None:
            facts = {k: obs[k] for k in ("max_context", "vision", "idle_unload_s")
                     if k in obs}
            if facts:
                self._detected.update(st.id, facts, source="health")

    # ---------- passive signals ----------
    def note_request_failure(self, backend_id: str, error: str) -> None:
        """Called by the proxy when a real request fails at connect/HTTP level.
        Connection-level failure => immediately offline (beats the probe clock)."""
        st = self.states.get(backend_id)
        if st is None:
            return   # backend deleted while the request was in flight
        st.last_error = error[:200]
        if isinstance(error, str) and ("connect" in error.lower() or "refused" in error.lower()
                                       or "timeout" in error.lower() or "unreachable" in error.lower()):
            # Connection-level failure: the engine (or the path to it) is
            # unobserved from here on, and this beats the probe clock - so
            # the wake window breaks here exactly as a failed probe breaks
            # it. The server-error branch below deliberately does NOT: the
            # engine answered, probes keep observing, the window stays valid.
            st.failures = max(st.failures, self.strikes)
            self._idle_at.pop(st.id, None)
            self._set_state(st, State.OFFLINE)
        else:
            # server-side error (500 etc): counts as a strike; the probe
            # (which resets failures on success) will confirm or clear it
            st.failures = min(st.failures + 1, self.fail_cap)
            if st.failures >= self.strikes:
                self._set_state(st, State.OFFLINE)

    def note_success(self, backend_id: str) -> None:
        st = self.states.get(backend_id)
        if st is None:
            return   # backend deleted while the request was in flight
        if st.state == State.OFFLINE:
            st.failures = 0
            self._set_state(st, State.ONLINE_LOADED)


async def _log_task(coro):
    try:
        await coro
    except Exception as e:  # noqa: BLE001
        import logging
        logging.getLogger("waypoint.backends").warning("on_event callback failed: %s", e)