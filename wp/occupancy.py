"""Engine-reported occupancy: see the work the router never dispatched (opt-in).

Waypoint's slot picture is built from its OWN dispatch records: a slot is
busy while a handle it handed out is live. Traffic that bypasses the
gateway - a client talking straight to the engine - is invisible to that
picture, so the router can dispatch into a box that is already full and
the job sits in the engine's queue while Waypoint believes it started.

This module closes the gap with the engine's own report. Engines that
export a rich JSON live block (the verified Strata and Basalt shapes;
field lists consolidated in wp/engines.py) answer GET /metrics with the
occupancy truth:

    {"live": {"state": "generating"|"idle"|"asleep"|"unloaded", "queued": 0, ...},
     "requests": [last ~12 COMPLETED jobs, newest first, each with
                  "duration_s", ...], ...}

  state   what the engine is doing right now: a job in process reads
          "generating" (the block's fields populate: phase, generated,
          tok_s, elapsed_s); idle = loaded with nothing running;
          unloaded = no model. Anything outside the known-idle set
          counts as busy - an engine saying it is doing SOMETHING must
          never read as free.
  queued  jobs WAITING for a slot, excluding the one in process - direct
          traffic shows up here the moment it arrives (verified: a second
          request sent straight at a busy engine flips queued 0 -> 1).

busy = (state not idle/unloaded) + queued. The engine counts every job,
Waypoint's or not, so the router takes max(own in-flight, engine busy) -
never the sum, which would double-count the jobs they share.

Cadence and failure rules mirror the thermal guard: a slow interval poll
(occupancy moves in seconds; the /health pace is for liveness), the
backend's own key as Bearer, unreadable/non-200/junk leaves the last
reading alone, and a reading older than STALE_FACTOR poll intervals is
IGNORED. An engine that does not report occupancy (Prometheus text, 404
or junk JSON) simply never produces a reading, so the
feature degrades to exactly the pre-feature behavior instead of pinning
a stale verdict. Off by default: Settings.occupancy_interval_s = 0
disables polling entirely and every busy_now() reads 0.

The monitor never gates anything by itself - it publishes readings and
fires on_change when the busy count moves, and the router (wp/router.py)
decides what to do with them: the dispatch gates and the queue-residue
pricing both consult busy_now().
"""
from __future__ import annotations

import asyncio
import logging
import statistics
import time
from dataclasses import dataclass

import httpx

from .backends import BackendState, State

log = logging.getLogger("waypoint.occupancy")

_POLL_TIMEOUT_S = 2.0

# The engine states that mean "nothing running". "asleep" is Basalt's
# parked state (idle-sleep): VRAM freed, weights stay RAM-resident, the
# engine wakes itself on the next request - a parked engine is not doing
# work and its own slots block agrees (active=0, queued=0), verified live
# on a parked box. "loading" must stay busy: waking IS work. Anything else
# the engine reports (verified live: "generating"; the test fake also uses
# "loading") means the box is doing work, and unknown vocabulary stays
# busy: a stuck exotic reading expires on its own via the freshness window
# rather than being guessed at.
IDLE_STATES = frozenset({"idle", "unloaded", "asleep"})

# The engine states that mean "parked but loaded": VRAM free, weights
# RAM-resident, wakes on request. Display-only (the chip); routing treats
# them exactly like idle. Strata never says "asleep" - its unloaded state
# arrives via /health loaded=false instead.
PARKED_STATES = frozenset({"asleep"})

# A reading older than this many poll intervals is missed-cycle territory
# (engine down, key rotated, network flap): ignore it rather than route on
# a guess about how busy a box was three cycles ago.
STALE_FACTOR = 3


@dataclass(frozen=True)
class LiveReading:
    """One parsed /metrics reading: how many engine slots are busy, the
    raw state string (diagnostics), the median duration of the
    engine's recent completed jobs (None = no evidence yet), and the
    validated fields of the engine's CURRENT job for the dashboard's
    progress strip (None = no active work, or nothing reported about it
    beyond the busy count)."""
    busy: int
    state: str | None
    median_dur_s: float | None
    progress: dict | None = None


def _nonneg_int(v):
    """A usable count: an int, not a bool, not negative. Junk reads as 0 -
    one bad field must not poison the whole reading."""
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        return 0
    return v


def _int_or_none(v):
    """A usable count that may simply be absent: junk reads as None (the
    field does not ride along), never as a guess."""
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        return None
    return v


def _pos_int_or_none(v):
    """A usable DENOMINATOR (max_tokens, prompt_total): 0 is not one."""
    n = _int_or_none(v)
    return n if n else None


def _float_or_none(v):
    """A usable rate or duration: a real number, not a bool, not negative."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if f >= 0 else None


def _parse_progress(live: dict, busy: int, queued: int) -> dict | None:
    """The engine's CURRENT-job fields, validated: what the dashboard's
    progress strip shows while a box works. Fully duck-typed: every field
    is optional, absent or junk fields are omitted and the strip falls
    back to what is there. Which fields a given engine fills (and which
    it never fills at all) is wire-shape knowledge - see the shape_notes
    in wp/engines.py. None when the engine reports no active work: the
    tile keeps its idle picture instead of showing a stale or empty bar."""
    if busy <= 0:
        return None
    p = {"queued": queued}
    phase = live.get("phase")
    if isinstance(phase, str) and phase.strip():
        p["phase"] = phase
    for src, dst in (("elapsed_s", "elapsed_s"), ("tok_s", "tok_s"),
                     ("prefill_tok_s_mean", "prefill_tok_s")):
        f = _float_or_none(live.get(src))
        if f is not None:
            p[dst] = f
    for src in ("generated", "prompt_tokens", "prompt_read"):
        n = _int_or_none(live.get(src))
        if n is not None:
            p[src] = n
    for src in ("max_tokens", "prompt_total"):
        n = _pos_int_or_none(live.get(src))
        if n is not None:
            p[src] = n
    # KV-cache occupancy for the current job (Basalt shape, live-verified
    # 2026-12-31): {used_tokens, capacity_tokens}. Both or nothing - the
    # dashboard's context bar is a ratio and half a ratio is not a fact.
    kv = live.get("kv")
    if isinstance(kv, dict):
        used = _int_or_none(kv.get("used_tokens"))
        cap = _pos_int_or_none(kv.get("capacity_tokens"))
        if used is not None and cap is not None:
            p["kv_used"] = used
            p["kv_cap"] = cap
    return p


def parse_live(body) -> LiveReading | None:
    """Extract occupancy from a decoded /metrics JSON body.

    Tolerant across the shapes real engines export; returns None when the
    body carries no occupancy at all (Prometheus text never reaches here -
    json() raises first - but a JSON body without a "live" block does)."""
    if not isinstance(body, dict):
        return None
    live = body.get("live")
    if not isinstance(live, dict):
        return None
    state = live.get("state")
    if not isinstance(state, str) or not state:
        state = None
    queued = _nonneg_int(live.get("queued"))
    if state is not None:
        processing = 0 if state in IDLE_STATES else 1
    else:
        # no usable state string: fall back to the slot block some shapes
        # report instead (live.slots.{active,queue_depth})
        processing = 0
        slots = live.get("slots")
        if isinstance(slots, dict):
            processing = 1 if _nonneg_int(slots.get("active")) else 0
            if "queued" not in live:
                queued = _nonneg_int(slots.get("queue_depth"))
    # median duration of completed jobs (rolling window, newest first on
    # the real engines): the router prices invisible work with it
    med = None
    reqs = body.get("requests")
    if isinstance(reqs, list):
        durs = [e["duration_s"] for e in reqs
                if isinstance(e, dict)
                and isinstance(e.get("duration_s"), (int, float))
                and not isinstance(e.get("duration_s"), bool)
                and e["duration_s"] > 0]
        if durs:
            med = float(statistics.median(durs))
    busy = processing + queued
    return LiveReading(busy=busy, state=state, median_dur_s=med,
                       progress=_parse_progress(live, busy, queued))


def metrics_url(st: BackendState) -> str:
    """The engine's /metrics endpoint: base_url host root, /v1 stripped."""
    base = st.backend.base_url.rstrip("/")
    host = base[: -len("/v1")] if base.endswith("/v1") else base
    return host + "/metrics"


def _fresh(st: BackendState, interval_s: float) -> bool:
    """True when the last published reading is new enough to act on:
    polling on, a reading exists, and it is not older than STALE_FACTOR
    poll intervals (missed-cycle territory - the engine may have moved on
    since)."""
    if interval_s <= 0 or st.occ_seen is None:
        return False
    return time.time() - st.occ_seen <= STALE_FACTOR * interval_s


def busy_now(st: BackendState, interval_s: float) -> int:
    """How many engine slots are busy RIGHT NOW per the engine's own last
    report - or 0 when there is nothing usable to act on (polling off,
    never polled, or the reading is older than STALE_FACTOR intervals).
    0 is exactly the pre-feature answer, so every degrade path lands on
    the old behavior."""
    if not _fresh(st, interval_s):
        return 0
    return st.occ_busy


def live_now(st: BackendState, interval_s: float) -> dict | None:
    """The last published current-job progress dict, or None: polling off,
    never polled, reading stale, or the engine reported no active work.
    Same freshness gate as busy_now() - a progress strip built on a stale
    reading would show work that may have ended minutes ago."""
    if not _fresh(st, interval_s):
        return None
    return st.occ_live


def parked_now(st: BackendState, interval_s: float) -> bool:
    """True when the engine's last report says it is PARKED: loaded, VRAM
    free, weights RAM-resident, wakes on the next request (Basalt's
    "asleep" under idle-sleep). Display-only composition - the prober
    state genuinely does not change (the model IS loaded); the card just
    stops claiming "Ready" when the engine says otherwise. Same freshness
    gate as busy_now(): polling off, never polled or stale reading all
    read False, so the chip degrades to today's Ready."""
    if not _fresh(st, interval_s):
        return False
    return st.occ_state in PARKED_STATES


class OccupancyMonitor:
    """Slow-cadence /metrics poller publishing engine-reported occupancy
    onto each backend's state. Read-only visibility: it never gates
    anything by itself, the router consults busy_now()."""

    def __init__(self, states: dict[str, BackendState], *,
                 interval: float = 0.0, on_change=None):
        self.states = states
        self.interval = interval          # 0 disables polling entirely
        # callback(backend_id, busy: int, state: str | None) whenever the
        # busy count MOVES between readings (up or down: a drained engine
        # must re-pump the router queue); sync or async, delivered like the
        # prober's on_event
        self.on_change = on_change
        self._task: asyncio.Task | None = None
        self._client: httpx.AsyncClient | None = None
        self._stop = asyncio.Event()

    def start(self) -> None:
        if self.interval <= 0:
            return                        # feature configured off; no task
        # trust_env=False: LAN-direct like the prober, never via proxies
        self._client = httpx.AsyncClient(timeout=_POLL_TIMEOUT_S,
                                         trust_env=False)
        self._task = asyncio.create_task(self._loop())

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

    async def reconfigure(self, *, interval: float | None = None) -> None:
        """Apply a new cadence from a config reload (0.8.0), including
        starting or stopping the task when the interval crosses zero.
        start() bails when interval <= 0 and stop() leaves _stop set, so a
        restart has to clear the event first. A cadence change while running
        binds at the next cycle - the sleep in flight is at most one old
        interval long."""
        if interval is None or interval == self.interval:
            return
        running = self._task is not None and not self._task.done()
        self.interval = interval
        if interval <= 0:
            if running:
                await self.stop()
        elif not running:
            self._stop.clear()
            self.start()

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval)
                break                     # stop() fired during the wait
            except asyncio.TimeoutError:
                pass
            # membership is re-read every cycle: backends can be added,
            # removed or toggled while the monitor sleeps
            watched = self._watched()
            if watched:
                await asyncio.gather(*(self._poll(st) for st in watched),
                                     return_exceptions=True)

    def _watched(self) -> list:
        """Backends worth polling this cycle: user-enabled and not
        known-dead (an OFFLINE box is the prober's problem; polling its
        /metrics just burns timeouts)."""
        return [st for st in self.states.values()
                if st.backend.enabled and st.state != State.OFFLINE]

    async def _poll(self, st: BackendState) -> None:
        url = metrics_url(st)
        headers = {}
        key = st.backend.resolved_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        try:
            assert self._client is not None
            r = await self._client.get(url, headers=headers)
            if r.status_code != 200:
                return                    # unknown reading; keep last value
            body = r.json()
        except Exception:                 # noqa: BLE001 - junk is normal here
            return                        # (Prometheus text, 401, dead box)
        reading = parse_live(body)
        if reading is None:
            return                        # engine does not report occupancy
        # publish FIRST, then notify: the callback re-pumps the router, and
        # a pump reading the pre-update busy count would act on the past
        moved = reading.busy != st.occ_busy
        st.occ_busy = reading.busy
        st.occ_state = reading.state
        st.occ_seen = time.time()
        st.occ_live = reading.progress
        if reading.median_dur_s is not None:
            st.occ_median_s = reading.median_dur_s
        if moved:
            log.debug("occupancy %s now %d busy (state=%s)",
                      st.id, reading.busy, reading.state)
            self._notify(st, reading)

    def _notify(self, st: BackendState, reading: LiveReading) -> None:
        if self.on_change is None:
            return
        try:
            result = self.on_change(st.id, reading.busy, reading.state)
            if asyncio.iscoroutine(result):
                task = asyncio.create_task(result)
                task.add_done_callback(_discard)
        except Exception as e:            # noqa: BLE001 - never break the loop
            log.warning("occupancy on_change callback failed: %s", e)


def _discard(task):
    try:
        task.result()
    except Exception as e:                # noqa: BLE001
        log.warning("occupancy on_change callback failed: %s", e)