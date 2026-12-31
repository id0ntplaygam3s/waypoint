"""GPU temperature display + optional thermal guard (0.4.5, widened 0.6.8;
hardware facts widened 0.6.9).

Every enabled backend is polled for its GPU temperature on a slow cadence
(Settings.thermal_interval_s - temperature moves in tens of seconds,
nowhere near the /health pace) so the overview shows temps fleet-wide.
The same poll extracts the engine's other hardware facts (0.6.9, widened
0.8.13 with the PCIe link): CPU utilization %, host RAM, VRAM used/total,
GPU power, the PCIe link generation ceiling and lane width, and, on
engines that report a per-card array, each card's own
temp/util/memory/power/PCIe. A backend
with ``thermal_guard`` enabled additionally gets the hysteresis
latch - two thresholds with a dead band between them stop the guard from
oscillating on a single noisy reading:

  temp >= thermal_disable_c  -> HOLD: the router stops dispatching here
  temp <= thermal_resume_c   -> release: routing resumes

Unguarded backends are display-only: nothing set a limit, so no reading
may change routing. The hold is runtime-only. It never touches
``Backend.enabled``, so a manual disable survives a cool-down, and the
dashboard/config keep showing the user's intent unchanged. Switching the
guard off releases an existing hold at once (the admin API does this): a
protective feature that outlives its own opt-in is not protective, it is
a surprise.

Temperature source, per backend:
  1. ``temp_url`` when set - any JSON endpoint, parsed tolerantly:
     parse_temp accepts a bare number, ``temperature``, ``gpu_temp``,
     ``temp_c``; parse_hardware additionally reads the nested hardware
     block (both shapes below) for the display facts.
  2. otherwise ``{base_url host}/metrics``. Two hardware shapes exist in
     the wild (verified on the live fleet): flat scalars
     (``hardware.gpu_temp`` / ``gpu_util`` / ``gpu_mem_used`` / ...) and a
     per-card array (``hardware.gpus[]`` with index/temp/util/mem_used/
     mem_total/power/pcie_* - which engines export which shape:
     wp/engines.py). Both shapes also carry the PCIe link facts: the
     generation ceiling and lane width (current gen idles down between
     requests, so the ceiling is the stable display figure), plus RX/TX
     throughput. On multi-GPU boxes the headline temp is the HOTTEST
     card and the headline link the SLOWEST card, matching what the
     engines themselves flatten to. An engine answering
     Prometheus text simply parses to nothing.
  Unreadable, non-200 or out-of-plausible-range readings leave the last
  value untouched. The guard NEVER engages on unknown temperature (a
  misconfigured source must not take boxes out of rotation), and a hold
  only releases on a proven cool reading - never on silence, because a
  protective feature that forgets it was protecting is not protective.
  CPU temperature is NOT collected by either hardware shape - there is
  nothing to display (see docs/backends.md).

Auth: the /metrics poll sends the backend's own configured key as Bearer
(the same credential the engine's /v1 API already uses). A 401 there is
just "temperature unknown", not a failure strike - the prober owns health.
"""
from __future__ import annotations

import asyncio
import logging
import time

import httpx

from .backends import BackendState, State

log = logging.getLogger("waypoint.thermal")

# Physically plausible GPU temperature window. Anything outside is sensor
# noise or a mis-parsed field: treat it as no reading at all, never as a
# verdict (the codebase's door-policy applies to engine reports too).
TEMP_MIN_C = -40.0
TEMP_MAX_C = 150.0

_POLL_TIMEOUT_S = 2.0


def parse_temp(body) -> float | None:
    """Extract a GPU temperature in Celsius from a decoded JSON body.

    Tolerant across the shapes real engines export; returns None for
    anything that is not a plausible temperature (including bools, which
    are not numbers here, and junk values outside TEMP_MIN/MAX_C)."""
    if isinstance(body, bool):
        return None
    if isinstance(body, (int, float)):
        return float(body) if TEMP_MIN_C <= body <= TEMP_MAX_C else None
    if not isinstance(body, dict):
        return None
    for key in ("temperature", "gpu_temp", "temp_c", "gpu_temperature_c"):
        v = body.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v) if TEMP_MIN_C <= v <= TEMP_MAX_C else None
    hw = body.get("hardware")
    if isinstance(hw, dict):
        v = hw.get("gpu_temp")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v) if TEMP_MIN_C <= v <= TEMP_MAX_C else None
    return None


def _num(v, lo=None, hi=None):
    """A plausible number or None. Bools are not numbers here (isinstance
    quirk), and values outside [lo, hi] are sensor noise, not readings."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if lo is not None and v < lo:
        return None
    if hi is not None and v > hi:
        return None
    return float(v)


def parse_hardware(body) -> dict | None:
    """Extract the hardware facts from a decoded /metrics JSON body.

    Handles both payload shapes real engines export (which engine exports
    which, verified: wp/engines.py):
    - flat scalars: hardware.gpu_temp / gpu_util / gpu_mem_used /
      gpu_mem_total / gpu_power, plus hardware.cpu / ram_used / ram_total;
    - per-card array: hardware.gpus[] entries with index/temp/util/
      mem_used/mem_total/power. 0.2.x also emits flat summaries next to
      the array (temp=max, util=avg, mem/power=summed across cards); the
      array wins per field, flat scalars are the fallback.
    Both shapes carry the PCIe link facts (0.8.13): per-card entries key
    pcie_gen_max/pcie_width/pcie_rx_mb/pcie_tx_mb, the flat shape
    prefixes them gpu_pcie_*.

    Returns a dict with gpus (per-card list or None), temp_c (the HOTTEST
    card - the guard must key on the worst case), cpu_pct, ram_used,
    ram_total (host memory, bytes), gpu_util (mean), vram_used/vram_total
    (bytes, summed), power_w (summed), gpu_count, and the PCIe link
    facts: pcie_gen_max/pcie_width (the SLOWEST card's generation
    ceiling and lane count) and pcie_rx_mb/pcie_tx_mb (summed). Fields
    the engine does not report (or reports implausibly) are None. None
    when the body has no hardware block at all."""
    if not isinstance(body, dict):
        return None
    hw = body.get("hardware")
    if not isinstance(hw, dict):
        return None
    out = {"gpus": None, "temp_c": None, "cpu_pct": None, "ram_used": None,
           "ram_total": None, "gpu_util": None, "vram_used": None,
           "vram_total": None, "power_w": None, "gpu_count": None,
           "pcie_gen_max": None, "pcie_width": None,
           "pcie_rx_mb": None, "pcie_tx_mb": None}
    cards = hw.get("gpus")
    if isinstance(cards, list) and cards:
        detail = []
        for c in cards:
            if not isinstance(c, dict):
                continue
            idx = c.get("index")
            t = _num(c.get("temp"), TEMP_MIN_C, TEMP_MAX_C)
            u = _num(c.get("util"), 0.0, 100.0)
            mu = _num(c.get("mem_used"), 0.0)
            mt = _num(c.get("mem_total"), 0.0)
            p = _num(c.get("power"), 0.0, 10000.0)
            pg = _num(c.get("pcie_gen_max"), 1, 8)
            pw = _num(c.get("pcie_width"), 1, 64)
            detail.append({
                "index": idx if isinstance(idx, int) and not isinstance(idx, bool) else None,
                "temp_c": t, "util_pct": u,
                "vram_used": int(mu) if mu is not None else None,
                "vram_total": int(mt) if mt is not None else None,
                "power_w": p,
                "pcie_gen_max": int(pg) if pg is not None else None,
                "pcie_width": int(pw) if pw is not None else None,
                "pcie_rx_mb": _num(c.get("pcie_rx_mb"), 0.0, 1e6),
                "pcie_tx_mb": _num(c.get("pcie_tx_mb"), 0.0, 1e6)})
        if detail:
            out["gpus"] = detail
            temps = [c["temp_c"] for c in detail if c["temp_c"] is not None]
            utils = [c["util_pct"] for c in detail if c["util_pct"] is not None]
            mus = [c["vram_used"] for c in detail if c["vram_used"] is not None]
            mts = [c["vram_total"] for c in detail if c["vram_total"] is not None]
            ps = [c["power_w"] for c in detail if c["power_w"] is not None]
            pgs = [c["pcie_gen_max"] for c in detail
                   if c["pcie_gen_max"] is not None]
            pws = [c["pcie_width"] for c in detail
                   if c["pcie_width"] is not None]
            prxs = [c["pcie_rx_mb"] for c in detail
                    if c["pcie_rx_mb"] is not None]
            ptxs = [c["pcie_tx_mb"] for c in detail
                    if c["pcie_tx_mb"] is not None]
            out["temp_c"] = max(temps) if temps else None
            out["gpu_util"] = sum(utils) / len(utils) if utils else None
            out["vram_used"] = sum(mus) if mus else None
            out["vram_total"] = sum(mts) if mts else None
            out["power_w"] = sum(ps) if ps else None
            # slowest link headlines (same worst-case philosophy as temp)
            out["pcie_gen_max"] = min(pgs) if pgs else None
            out["pcie_width"] = min(pws) if pws else None
            out["pcie_rx_mb"] = sum(prxs) if prxs else None
            out["pcie_tx_mb"] = sum(ptxs) if ptxs else None
    if out["temp_c"] is None:
        out["temp_c"] = _num(hw.get("gpu_temp"), TEMP_MIN_C, TEMP_MAX_C)
    if out["gpu_util"] is None:
        out["gpu_util"] = _num(hw.get("gpu_util"), 0.0, 100.0)
    if out["vram_used"] is None:
        v = _num(hw.get("gpu_mem_used"), 0.0)
        out["vram_used"] = int(v) if v is not None else None
    if out["vram_total"] is None:
        v = _num(hw.get("gpu_mem_total"), 0.0)
        out["vram_total"] = int(v) if v is not None else None
    if out["power_w"] is None:
        out["power_w"] = _num(hw.get("gpu_power"), 0.0, 10000.0)
    if out["pcie_gen_max"] is None:
        v = _num(hw.get("gpu_pcie_gen_max"), 1, 8)
        out["pcie_gen_max"] = int(v) if v is not None else None
    if out["pcie_width"] is None:
        v = _num(hw.get("gpu_pcie_width"), 1, 64)
        out["pcie_width"] = int(v) if v is not None else None
    if out["pcie_rx_mb"] is None:
        out["pcie_rx_mb"] = _num(hw.get("gpu_pcie_rx_mb"), 0.0, 1e6)
    if out["pcie_tx_mb"] is None:
        out["pcie_tx_mb"] = _num(hw.get("gpu_pcie_tx_mb"), 0.0, 1e6)
    out["cpu_pct"] = _num(hw.get("cpu"), 0.0, 100.0)
    v = _num(hw.get("ram_used"), 0.0)
    out["ram_used"] = int(v) if v is not None else None
    v = _num(hw.get("ram_total"), 0.0)
    out["ram_total"] = int(v) if v is not None else None
    stat = body.get("hardware_static")
    if isinstance(stat, dict):
        gc = stat.get("gpu_count")
        if isinstance(gc, int) and not isinstance(gc, bool) and gc > 0:
            out["gpu_count"] = gc
    return out


def temp_source_url(st: BackendState) -> str:
    """Where this backend's temperature is read from (explicit URL wins)."""
    b = st.backend
    if b.temp_url:
        return b.temp_url
    base = b.base_url.rstrip("/")
    host = base[: -len("/v1")] if base.endswith("/v1") else base
    return host + "/metrics"


class ThermalGuard:
    """Slow-cadence temperature poller + hysteresis latch per backend."""

    def __init__(self, states: dict[str, BackendState], *,
                 interval: float = 20.0, on_change=None):
        self.states = states
        self.interval = interval          # 0 disables polling entirely
        # callback(backend_id, held: bool, temp_c: float) on engage/release;
        # sync or async, delivered like the prober's on_event
        self.on_change = on_change
        self._task: asyncio.Task | None = None
        self._client: httpx.AsyncClient | None = None
        self._stop = asyncio.Event()

    def start(self) -> None:
        if self.interval <= 0:
            return                        # guard configured off; no task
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
            # removed or toggled while the guard sleeps
            pollable = self._pollable()
            if pollable:
                await asyncio.gather(*(self._poll(st) for st in pollable),
                                     return_exceptions=True)

    def _pollable(self) -> list:
        """Backends worth polling this cycle: user-enabled and not
        known-dead (an OFFLINE box is the prober's problem; polling its
        /metrics just burns timeouts). Guard status does NOT gate the
        poll (0.6.8): temperature is a fleet-wide display fact, only
        the latch is opt-in."""
        return [st for st in self.states.values()
                if st.backend.enabled and st.state != State.OFFLINE]

    async def _poll(self, st: BackendState) -> None:
        url = temp_source_url(st)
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
            hw = parse_hardware(body)
            # a custom temp_url may answer with a bare top-level reading
            # instead of a hardware block - parse_temp still owns that path
            t = hw["temp_c"] if hw is not None else parse_temp(body)
        except Exception:                 # noqa: BLE001 - junk is normal here
            return                        # (Prometheus text, 401, dead box)
        if hw is not None:
            # Snapshot semantics: the display facts are overwritten on every
            # readable poll (None = the engine stopped reporting that field).
            # temp_c is the exception - the guard latch keeps its last real
            # reading on silence (module docstring: never forget it protected).
            st.gpus_detail = hw["gpus"]
            st.cpu_pct = hw["cpu_pct"]
            st.ram_used = hw["ram_used"]
            st.ram_total = hw["ram_total"]
            st.gpu_util = hw["gpu_util"]
            st.vram_used = hw["vram_used"]
            st.vram_total = hw["vram_total"]
            st.power_w = hw["power_w"]
            st.pcie_gen_max = hw["pcie_gen_max"]
            st.pcie_width = hw["pcie_width"]
            st.pcie_rx_mb = hw["pcie_rx_mb"]
            st.pcie_tx_mb = hw["pcie_tx_mb"]
            if hw["gpu_count"] is not None:
                st.gpu_count = hw["gpu_count"]
        if t is None:
            return
        st.temp_c = t
        st.temp_seen = time.time()
        self._apply(st, t)

    def _apply(self, st: BackendState, t: float) -> None:
        """The hysteresis latch. Engage at/above disable, release at/below
        resume, hold position in between; unknown readings never reach
        here, so silence can never flip the latch. Guard OFF (0.6.8) is
        display-only: no limit was set, so no reading may route."""
        b = st.backend
        if not b.thermal_guard:
            return
        if not st.thermal_hold and t >= b.thermal_disable_c:
            st.thermal_hold = True
            log.warning("thermal hold: %s at %.1f C (disable at %.1f C)",
                        st.id, t, b.thermal_disable_c)
            self._notify(st, True, t)
        elif st.thermal_hold and t <= b.thermal_resume_c:
            st.thermal_hold = False
            log.info("thermal release: %s cooled to %.1f C (resume at %.1f C)",
                     st.id, t, b.thermal_resume_c)
            self._notify(st, False, t)

    def _notify(self, st: BackendState, held: bool, t: float) -> None:
        if self.on_change is None:
            return
        try:
            result = self.on_change(st.id, held, t)
            if asyncio.iscoroutine(result):
                task = asyncio.create_task(result)
                task.add_done_callback(_discard)
        except Exception as e:            # noqa: BLE001 - never break the loop
            log.warning("thermal on_change callback failed: %s", e)


def _discard(task):
    try:
        task.result()
    except Exception as e:                # noqa: BLE001
        log.warning("thermal on_change callback failed: %s", e)