"""GPU temperature display + optional thermal guard (0.4.5, widened 0.6.8).

Every enabled backend is polled for its GPU temperature on a slow cadence
(Settings.thermal_interval_s - temperature moves in tens of seconds,
nowhere near the /health pace) so the overview shows temps fleet-wide.
A backend with ``thermal_guard`` enabled additionally gets the hysteresis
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
  1. ``temp_url`` when set - any JSON endpoint, parsed tolerantly
     (parse_temp): bare number, ``temperature``, ``gpu_temp``, ``temp_c``
     or a nested ``hardware.gpu_temp`` (the Strata 0.2.x /metrics shape,
     verified on the live fleet).
  2. otherwise ``{base_url host}/metrics`` - Strata answers JSON with
     ``hardware.gpu_temp``; a stock llama.cpp answers Prometheus text,
     which simply parses to nothing.
  Unreadable, non-200 or out-of-plausible-range readings leave the last
  value untouched. The guard NEVER engages on unknown temperature (a
  misconfigured source must not take boxes out of rotation), and a hold
  only releases on a proven cool reading - never on silence, because a
  protective feature that forgets it was protecting is not protective.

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
            t = parse_temp(r.json())
        except Exception:                 # noqa: BLE001 - junk is normal here
            return                        # (Prometheus text, 401, dead box)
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