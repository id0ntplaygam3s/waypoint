"""Router benchmark: predictive routing vs baselines on simulated fleets.

Answers the question the live trial could not: does Waypoint's ETA routing
actually beat naive policies when machines are close in speed and the right
call is ambiguous?

Design
------
- TIME-COMPRESSED REPLAY: the real wp.router.Router + wp.stats.Learner are
  driven against a simulated fleet at --scale x real speed (default 50).
  Token counts are real; durations are divided by scale. Router time
  constants (aging tau, max queue wait) are scaled the same way, so the
  routing math sees identical relative numbers to a real cluster.
- Windows asyncio timer jitter (~1-5 ms) is noise on millisecond-scale
  jobs. It is symmetric across policies and averages out over >=60 jobs;
  aggregates, not single jobs, are the signal.
- Policies share one fleet simulator and one seeded traffic stream, so the
  only difference between them is the routing rule.

Policies
--------
  waypoint       the real Router (ETA + queue + aging + learner)
  oracle         real Router machinery with PERFECT stats: true speeds,
                 true cold load, true output lengths, AND live contention
                 state - the achievable ceiling for this fleet
  bad_guess      real Router, but no learning (seeds only) and a fixed
                 16-token output guess for every request (approved
                 "bad output-length guess" baseline)
  round_robin   naive: rotate over backends, ignore load
  least_conn    naive: fewest queued+running, ignore speeds
  fastest_seed  static config order (seed decode desc): what a plain
                 "use the fast box" setup does today

Scenarios / profiles / metrics: see --help. Outputs a markdown table plus
raw JSON. Run:  python scripts/bench_router.py --quick   (smoke)
                python scripts/bench_router.py           (full matrix)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
import zlib
from dataclasses import dataclass, field

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, os.path.join(_ROOT, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wp.backends import BackendState, State          # noqa: E402
from wp.config import Backend, Config, Settings     # noqa: E402
from wp.router import Job, Router                    # noqa: E402
from wp.stats import BackendStats, Learner           # noqa: E402

POLICIES = ["waypoint", "oracle", "bad_guess", "round_robin", "least_conn", "fastest_seed"]


# --------------------------------------------------------------------------
# scenario definitions (all speeds in REAL tok/s; harness scales them)
# --------------------------------------------------------------------------

@dataclass
class MachineSpec:
    id: str
    decode_tps: float          # real tokens/sec
    prefill_tps: float         # real prompt tokens/sec
    cold_load_s: float         # real seconds to load when unloaded
    idle_unload_s: float = 900.0
    slots: int = 1
    # contention episodes (the 5 tok/s phenomenon seen on the real fleet):
    episode_p: float = 0.0     # probability a job start begins an episode
    episode_factor: float = 1.0  # decode-speed multiplier during episode
    episode_jobs: int = 0      # jobs the episode lasts


SCENARIOS: dict[str, list[MachineSpec]] = {
    # mirrors the measured home lab: pc fast, s1 mid with flaky episodes,
    # s2 same speed as s1 but huge cold load
    "real_fleet": [
        MachineSpec("pc", 270, 1600, 20, episode_p=0.05, episode_factor=0.30, episode_jobs=2),
        MachineSpec("s1", 85, 900, 3, episode_p=0.12, episode_factor=0.06, episode_jobs=3),
        MachineSpec("s2", 85, 900, 80, episode_p=0.08, episode_factor=0.10, episode_jobs=2),
    ],
    # THE HARD CASE: speeds within ~12% of each other, one slow-cold box
    "close": [
        MachineSpec("a", 90, 1200, 5, episode_p=0.06, episode_factor=0.4, episode_jobs=2),
        MachineSpec("b", 85, 1100, 5, episode_p=0.06, episode_factor=0.4, episode_jobs=2),
        MachineSpec("c", 80, 1000, 40, episode_p=0.06, episode_factor=0.4, episode_jobs=2),
    ],
    # close speeds + frequent contention episodes (worst realistic case)
    "noisy": [
        MachineSpec("a", 90, 1200, 5, episode_p=0.20, episode_factor=0.15, episode_jobs=3),
        MachineSpec("b", 85, 1100, 5, episode_p=0.20, episode_factor=0.15, episode_jobs=3),
        MachineSpec("c", 80, 1000, 40, episode_p=0.20, episode_factor=0.15, episode_jobs=3),
    ],
    # one fast, one mid, one slow: spread-out speeds
    "hetero": [
        MachineSpec("fast", 270, 1600, 15),
        MachineSpec("mid", 100, 1000, 10),
        MachineSpec("slow", 40, 800, 5),
    ],
}

PROFILES = ["mixed", "burst", "sequential"]


TARGET_LOAD = 0.6  # every scenario targets this fraction of fleet capacity


def _fleet_capacity(specs: list[MachineSpec]) -> float:
    """Steady-state jobs/real-second of the fleet, episode-inflated.

    Uses the same mean job size gen_traffic emits (mean 450 input tokens,
    mean 320 output tokens) and the episode-weighted decode speed of each
    machine, so arrival pacing is calibrated per scenario instead of with
    fixed offsets that only fit one fleet speed."""
    mean_in, mean_out = 450.0, 0.8 * 80 + 0.2 * 1280
    cap = 0.0
    for m in specs:
        if m.episode_p > 0 and m.episode_factor < 1.0:
            # cycle = (mean non-starting rolls) + episode jobs; geometric
            # re-roll at episode end gives (1/p - 1) ordinary jobs between
            # cycles, then m.episode_jobs slow ones
            cycle = (1.0 / m.episode_p - 1.0) + m.episode_jobs
            slow_frac = min(1.0, m.episode_jobs / cycle)
            tps_eff = m.decode_tps * ((1.0 - slow_frac)
                                      + slow_frac * m.episode_factor)
        else:
            tps_eff = m.decode_tps
        svc_s = mean_in / m.prefill_tps + mean_out / tps_eff
        cap += m.slots / svc_s
    return cap


def gen_traffic(rng: random.Random, profile: str, n: int, scale: float,
                specs: list[MachineSpec] | None = None, burst_pause_s: float = 0.0,
                burst_size: int = 4, intra_gap_s: float = 0.0):
    """Seeded traffic: list of (input_tokens, out_tokens, arrival_offset_real_s).

    Arrival pacing is CAPACITY-AWARE: with specs, every profile targets
    TARGET_LOAD x fleet capacity, so all scenarios run at the same relative
    load and the cells measure routing quality, not queue-cap overflow (a
    fixed 6-12 s burst pause oversubscribed the slow noisy fleet ~2x, where
    even the oracle rejects a third of the jobs). Without specs the legacy
    fixed offsets are used.

    mixed:        personal-use shape - 80% short chat (32-128 tok), 20% long
                  essays/reasoning (512-2048 tok), exponential inter-arrival.
    burst:        groups of `burst_size` arrive `intra_gap_s` apart (0 =
                  simultaneously, the Phase-B pattern), then a pause sized
                  so the group rate = TARGET_LOAD x cap (or `burst_pause_s`).
    sequential:   one at a time, no contention; with burst_pause_s > 0 a
                  jittered gap separates consecutive jobs (gap-regime knob).
    """
    jobs = []
    t = 0.0
    i = 0
    if specs is not None:
        lam = TARGET_LOAD * _fleet_capacity(specs)      # jobs/real-second
        mixed_gap = 1.0 / lam
        burst_pause = 4.0 / lam                          # 4 jobs per interval
    while len(jobs) < n:
        if profile == "burst":
            k = min(burst_size, n - len(jobs))
            for j in range(k):
                jobs.append((rng.randint(100, 800),
                             _out_len(rng),
                             t + j * intra_gap_s))
                i += 1
            if specs is not None:
                if burst_pause_s > 0:
                    t += burst_pause_s * rng.uniform(0.8, 1.2)  # explicit regime
                else:
                    t += burst_pause * rng.uniform(0.8, 1.2)  # jittered interval
            else:
                t += rng.uniform(6.0, 12.0)  # legacy fixed pause
        elif profile == "sequential":
            jobs.append((rng.randint(100, 800), _out_len(rng), t))
            i += 1
            if burst_pause_s > 0:
                t += burst_pause_s * rng.uniform(0.8, 1.2)  # explicit gap regime
            # else 0.0: arrival task waits for completion itself
        else:  # mixed
            jobs.append((rng.randint(100, 800), _out_len(rng), t))
            i += 1
            if specs is not None:
                t += rng.expovariate(1.0 / mixed_gap)
            else:
                t += rng.expovariate(1.0 / 5.0)  # legacy 5 s mean
    return [(inp, out, off / scale) for (inp, out, off) in jobs]


def _out_len(rng: random.Random) -> int:
    if rng.random() < 0.8:
        return rng.randint(32, 128)
    return rng.randint(512, 2048)


# --------------------------------------------------------------------------
# fleet simulator (policy-agnostic; all policies run their jobs through it)
# --------------------------------------------------------------------------

@dataclass
class JobResult:
    prefill_s: float
    decode_s: float
    cold_s: float
    out_tokens: int


class _Engine:
    """FIFO engine with `slots` workers, cold-load accounting and episodes.

    Loads/idle-unloads are announced to the router through `notify` (the
    harness stand-in for Waypoint's /health prober): without the loaded
    announcement the router would charge cold-load priors to machines that
    are actually warm, distorting every routing decision."""

    def __init__(self, spec: MachineSpec, scale: float, rng: random.Random, notify):
        self.spec = spec
        self.scale = scale
        self.rng = rng
        self.notify = notify           # callback(bid, State)
        self.queue: asyncio.Queue = asyncio.Queue()
        self.running = 0
        self.loaded = False
        self.last_done = 0.0
        self.episode_left = 0
        # load accounting (wake trials): how many cold loads this engine paid
        # and how long it spent loaded, in real seconds
        self.loads = 0
        self.load_started: float | None = None
        self.loaded_total_s = 0.0
        self.workers: list[asyncio.Task] = []

    def start(self):
        for _ in range(max(self.spec.slots, 1)):
            self.workers.append(asyncio.create_task(self._worker()))

    def stop(self):
        for w in self.workers:
            w.cancel()

    def settle(self):
        """Close an open load window (engine never unloaded before stop)."""
        if self.load_started is not None:
            self.loaded_total_s += time.time() - self.load_started
            self.load_started = None

    @property
    def busy(self) -> int:
        return self.queue.qsize() + self.running

    async def submit(self, job: Job) -> JobResult:
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        await self.queue.put((job, fut))
        return await fut

    async def _worker(self):
        while True:
            job, fut = await self.queue.get()
            self.running += 1
            try:
                res = await self._execute(job)
            except Exception as e:  # noqa: BLE001
                if not fut.done():
                    fut.set_exception(e)
                self.running -= 1
                continue
            self.running -= 1
            self.last_done = time.time()
            if not fut.done():
                fut.set_result(res)

    async def _execute(self, job: Job) -> JobResult:
        spec = self.spec
        s = self.scale
        # CRITICAL: the engine always runs the TRUE output length; the policy's
        # prediction (job.output_pred) only influences routing decisions.
        true_out = int(getattr(job, "true_out", job.output_pred))
        cold_s = 0.0
        if not self.loaded:
            cold_s = spec.cold_load_s / s * (0.9 + 0.2 * self.rng.random())
            if cold_s > 0:
                self.loads += 1
                self.load_started = time.time()
                await asyncio.sleep(cold_s)
            self.loaded = True
            self.notify(self.spec.id, State.ONLINE_LOADED)   # prober sees it warm
        prefill_s = job.input_tokens / (spec.prefill_tps * s) * (0.9 + 0.2 * self.rng.random())
        await asyncio.sleep(prefill_s)
        # contention episode?
        if self.episode_left <= 0 and self.rng.random() < spec.episode_p:
            self.episode_left = spec.episode_jobs
        factor = spec.episode_factor if self.episode_left > 0 else 1.0
        if self.episode_left > 0:
            self.episode_left -= 1
        tps = spec.decode_tps * s * factor * (0.9 + 0.2 * self.rng.random())
        decode_s = max(true_out, 1) / tps
        await asyncio.sleep(decode_s)
        return JobResult(prefill_s=prefill_s, decode_s=decode_s, cold_s=cold_s,
                         out_tokens=true_out)


class SimFleet:
    def __init__(self, specs: list[MachineSpec], scale: float, seed: int,
                 on_state=None):
        self.scale = scale
        self.on_state = on_state           # callback(bid, State) or None
        self.rng = random.Random(seed)
        self.specs = {m.id: m for m in specs}
        self.engines = {m.id: _Engine(m, scale, self.rng, self._notify) for m in specs}
        self._stop = asyncio.Event()
        self._ticker: asyncio.Task | None = None
        self._tasks: set = set()

    def start(self):
        for eng in self.engines.values():
            eng.start()
        if any(m.idle_unload_s > 0 for m in self.specs.values()):
            self._ticker = asyncio.create_task(self._unload_loop())

    def stop(self):
        self._stop.set()
        if self._ticker:
            self._ticker.cancel()
        for eng in self.engines.values():
            eng.settle()
            eng.stop()

    def load_stats(self) -> tuple[int, float]:
        """(cold loads paid fleet-wide, loaded-seconds in real equivalents)."""
        return (sum(e.loads for e in self.engines.values()),
                sum(e.loaded_total_s for e in self.engines.values()) * self.scale)

    def submit(self, bid: str, job: Job):
        return self.engines[bid].submit(job)

    async def _unload_loop(self):
        check = 0.2  # sim-seconds between unload checks
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=check)
                continue
            except asyncio.TimeoutError:
                pass
            now = time.time()
            for bid, eng in self.engines.items():
                spec = self.specs[bid]
                if (eng.loaded and spec.idle_unload_s > 0 and eng.busy == 0
                        and now - eng.last_done >= spec.idle_unload_s / self.scale):
                    eng.settle()
                    eng.loaded = False
                    if self.on_state:
                        self._notify(bid, State.ONLINE_IDLE)

    def _notify(self, bid: str, state: State):
        if self.on_state:
            result = self.on_state(bid, state)
            if asyncio.iscoroutine(result):
                task = asyncio.create_task(_swallow(result))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)


async def _swallow(coro):
    try:
        await coro
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------
# stub learners for oracle / bad_guess
# --------------------------------------------------------------------------

class PerfectLearner:
    """Oracle: exact scaled stats for every backend, INCLUDING live contention
    episodes - the true ceiling. A nominal-only oracle would be misled by an
    episode mid-flight (it would keep routing to a machine it believes is
    fast but is currently at 0.4x), which measures the oracle's ignorance,
    not the routing ceiling. `fleet` is attached after construction."""

    def __init__(self, specs: dict[str, MachineSpec], scale: float):
        self._specs = specs
        self._scale = scale
        self.fleet = None
        self._base = {bid: BackendStats(decode_tps=m.decode_tps * scale,
                                        prefill_tps=m.prefill_tps * scale,
                                        cold_load_s=m.cold_load_s / scale,
                                        out_tokens_mean=0.0)
                      for bid, m in specs.items()}

    def get(self, bid: str) -> BackendStats:
        st = self._base[bid]
        if self.fleet is not None:
            eng = self.fleet.engines.get(bid)
            if eng is not None and eng.episode_left > 0:
                st.decode_tps = self._specs[bid].decode_tps * self._scale \
                    * self._specs[bid].episode_factor
            else:
                st.decode_tps = self._specs[bid].decode_tps * self._scale
        return st

    def close(self):
        pass


class SeedOnlyLearner:
    """Bad guess baseline: no learning at all - stats stay empty so the
    router falls back to config seeds for speeds, and output length is a
    fixed wrong guess applied at job creation."""

    def get(self, bid: str) -> BackendStats:
        return BackendStats()

    def close(self):
        pass


# --------------------------------------------------------------------------
# one benchmark run
# --------------------------------------------------------------------------

@dataclass
class RunResult:
    policy: str
    scenario: str
    profile: str
    repeat: int
    n: int                      # completed jobs
    total: int                  # jobs offered
    mean_done_s: float        # real-second equivalents
    p95_done_s: float
    mean_wait_s: float
    p95_wait_s: float
    max_wait_s: float
    wall_s: float
    loads: int = 0                  # cold loads paid fleet-wide (incl. wakes)
    loaded_time_s: float = 0.0      # total time engines spent loaded (real eq.)
    errors: int = 0
    error_kinds: list = field(default_factory=list)
    per_job: list = field(default_factory=list)   # index-aligned (done_s, wait_s, bid,
                                                  # cold_load_s); None where rejected/errored
                                                  # cold_load_s = sim-seconds of cold load
                                                  # this job paid (0 = engine was warm)
    wake_events: list = field(default_factory=list)  # [sim_s, bid, paid_load] for waker fires


async def run_one(policy: str, scenario: str, profile: str, n: int, scale: float,
                  seed: int, repeat: int, wake_after: int = 0,
                  burst_pause_s: float = 0.0, burst_size: int = 4,
                  intra_gap_s: float = 0.0) -> RunResult:
    specs = SCENARIOS[scenario]
    spec_map = {m.id: m for m in specs}
    traffic = gen_traffic(random.Random(seed), profile, n, scale, specs,
                          burst_pause_s=burst_pause_s, burst_size=burst_size,
                          intra_gap_s=intra_gap_s)

    # backend configs: seeds = truth (what a well-configured admin would set)
    backends = [Backend(id=m.id, name=m.id, base_url=f"http://{m.id}.invalid/v1",
                        slots=m.slots,
                        seed_decode_tps=m.decode_tps * scale,
                        seed_prefill_tps=m.prefill_tps * scale,
                        seed_cold_load_s=m.cold_load_s / scale,
                        idle_unload_s=m.idle_unload_s / scale)
                for m in specs]
    settings = Settings(default_model="m", output_len_default=400,
                        wake_faster_after=wake_after)
    config = Config(settings=settings, backends=backends)
    states = {}
    for b in backends:
        st = BackendState(b)
        st.state = State.ONLINE_IDLE
        states[b.id] = st

    router_policies = policy in ("waypoint", "oracle", "bad_guess")
    router = None
    learner = None
    if policy == "waypoint":
        learner = Learner(":memory:")
        router = Router(config, states, learner,
                        aging_tau_s=30.0 / scale, max_queue_wait_s=120.0 / scale,
                        divert_wait_s=20.0 / scale)

        def on_state(bid, new):
            states[bid].state = new
            return router.on_event("state_change", f"{bid}:{new.value}")
    elif policy == "oracle":
        learner = PerfectLearner(spec_map, scale)
        router = Router(config, states, learner,
                        aging_tau_s=30.0 / scale, max_queue_wait_s=120.0 / scale,
                        divert_wait_s=20.0 / scale)

        def on_state(bid, new):
            states[bid].state = new
            return router.on_event("state_change", f"{bid}:{new.value}")
    elif policy == "bad_guess":
        learner = SeedOnlyLearner()
        router = Router(config, states, learner,
                        aging_tau_s=30.0 / scale, max_queue_wait_s=120.0 / scale,
                        divert_wait_s=20.0 / scale)

        def on_state(bid, new):
            states[bid].state = new
            return router.on_event("state_change", f"{bid}:{new.value}")

    fleet = SimFleet(specs, scale, seed + 777,
                     on_state=on_state if router_policies else None)
    t0_ref = [0.0]   # set when the run starts; stamps wake events in sim seconds
    if wake_after > 0 and router is not None:
        async def virtual_waker(bid: str, model: str) -> bool:
            """Stand-in for the proxy's one-token wake: pay the cold load in
            sim time, announce warm, start the idle timer."""
            eng = fleet.engines[bid]
            t_rel = (time.time() - t0_ref[0]) * scale
            if eng.loaded:
                wake_events.append([t_rel, bid, False])   # already warm: nothing paid
                return True
            eng.loads += 1
            eng.load_started = time.time()
            await asyncio.sleep(spec_map[bid].cold_load_s / scale
                                * (0.9 + 0.2 * fleet.rng.random()))
            eng.loaded = True
            eng.last_done = time.time()
            fleet._notify(bid, State.ONLINE_LOADED)
            wake_events.append([t_rel, bid, True])
            return True
        router.waker = virtual_waker
    if policy == "oracle":
        learner.fleet = fleet          # oracle sees live episode state
    fleet.start()

    rr_counter = [0]

    def pick_static():
        # fastest seed, tie-break quality then id
        return min(specs, key=lambda m: (-m.decode_tps, m.id)).id

    def pick_round_robin():
        bid = specs[rr_counter[0] % len(specs)].id
        rr_counter[0] += 1
        return bid

    def pick_least_conn():
        return min(specs, key=lambda m: (fleet.engines[m.id].busy, -m.decode_tps, m.id)).id

    results: list = [None] * len(traffic)   # (done_s, wait_s, bid, cold_s) real-equivalents
    wake_events: list = []                  # filled by virtual_waker (if installed)
    errors: list[str] = []

    async def arrival(inp: int, out: int, offset_s: int, idx: int):
        if offset_s > 0:
            await asyncio.sleep(offset_s)
        t_arr = time.time()
        job = Job(rid=f"b{idx}", input_tokens=float(inp), output_pred=float(out), model="")
        job.true_out = out   # the engine ALWAYS runs this; output_pred is the routing guess
        try:
            if router is not None:
                if policy == "oracle":
                    job.output_pred = float(out)          # oracle knows the length
                elif policy == "bad_guess":
                    job.output_pred = 16.0                # fixed wrong guess
                else:  # waypoint: mirror the proxy's prediction rule exactly
                    preds = [learner.get(bid).out_tokens_mean for bid in states]
                    preds = [p for p in preds if p > 0]
                    job.output_pred = float(max(preds) if preds
                                            else settings.output_len_default)
                bid, _st, _h, _br = await router.submit(job)
                t_disp = time.time()
                res = await fleet.submit(bid, job)
                if policy == "waypoint":
                    m = spec_map[bid]
                    learner.record_request(
                        bid, int(inp), res.out_tokens, res.prefill_s, res.decode_s,
                        res.cold_s if res.cold_s > 0 else None,
                        seed_decode_tps=m.decode_tps * scale,
                        seed_prefill_tps=m.prefill_tps * scale,
                        seed_cold_load_s=m.cold_load_s / scale)
                await router.finish(job)
            else:
                bid = {"round_robin": pick_round_robin,
                       "least_conn": pick_least_conn,
                       "fastest_seed": pick_static}[policy]()
                t_disp = t_arr
                res = await fleet.submit(bid, job)
        except Exception as e:  # noqa: BLE001 - a policy must never crash the run
            errors.append(f"{type(e).__name__}: {e}")
            return
        t_done = time.time()
        results[idx] = ((t_done - t_arr) * scale, (t_disp - t_arr) * scale,
                        bid, res.cold_s * scale if res is not None else 0.0)

    t0 = time.time()
    t0_ref[0] = t0
    tasks = []
    if profile == "sequential":
        prev = 0.0
        for i, (inp, out, off) in enumerate(traffic):
            await arrival(inp, out, off - prev, i)  # sleep the gap, then run
            prev = off
    else:
        for i, (inp, out, off) in enumerate(traffic):
            tasks.append(asyncio.create_task(arrival(inp, out, off, i)))
        await asyncio.gather(*tasks)
    wall = (time.time() - t0) * scale

    fleet.stop()
    loads, loaded_s = fleet.load_stats()
    await asyncio.gather(*fleet_engines_tasks(fleet), return_exceptions=True)
    if learner is not None:
        learner.close()

    # per_job stays index-aligned (None = rejected/errored) so regret can pair
    # the SAME job across policies; means/p95s are over completed jobs only.
    completed = [r for r in results if r is not None]
    dones = sorted(r[0] for r in completed)
    waits = sorted(r[1] for r in completed)

    def pct(sorted_list, p):
        if not sorted_list:
            return 0.0
        k = min(len(sorted_list) - 1, int(p / 100.0 * len(sorted_list)))
        return sorted_list[k]

    return RunResult(policy=policy, scenario=scenario, profile=profile, repeat=repeat,
                     n=len(completed), total=len(traffic), loads=loads,
                     loaded_time_s=loaded_s,
                     mean_done_s=statistics.mean(dones) if dones else 0.0,
                     p95_done_s=pct(dones, 95),
                     mean_wait_s=statistics.mean(waits) if waits else 0.0,
                     p95_wait_s=pct(waits, 95),
                     max_wait_s=waits[-1] if waits else 0.0,
                     wall_s=wall,
                     errors=len(errors), error_kinds=errors,
                     per_job=results, wake_events=wake_events)


def fleet_engines_tasks(fleet: SimFleet):
    return [w for eng in fleet.engines.values() for w in eng.workers]


# --------------------------------------------------------------------------
# matrix runner + reporting
# --------------------------------------------------------------------------

def summarize(runs: list[RunResult]) -> dict:
    by_policy: dict[str, list[RunResult]] = {}
    for r in runs:
        by_policy.setdefault(r.policy, []).append(r)
    out = {}
    for pol, rs in by_policy.items():
        out[pol] = {
            "mean_done_s": statistics.mean(r.mean_done_s for r in rs),
            "p95_done_s": statistics.mean(r.p95_done_s for r in rs),
            "mean_wait_s": statistics.mean(r.mean_wait_s for r in rs),
            "p95_wait_s": statistics.mean(r.p95_wait_s for r in rs),
            "max_wait_s": max(r.max_wait_s for r in rs),
            "jobs": sum(r.n for r in rs),
            "total": sum(r.total for r in rs),
            "loads": sum(r.loads for r in rs),
            "loaded_time_s": sum(r.loaded_time_s for r in rs),
            "errors": sum(r.errors for r in rs),
        }
    return out


def regret_vs_oracle(runs: list[RunResult]) -> float:
    """Mean per-job completion penalty of each policy vs the oracle on the
    same traffic stream. Jobs are paired by arrival index and only jobs that
    COMPLETED under both policies count - a rejection is not a fast job, and
    unpaired lists would compare different jobs."""
    oracle: dict[tuple, list] = {}
    for r in runs:
        if r.policy == "oracle":
            oracle[(r.scenario, r.profile, r.repeat)] = r.per_job
    out: dict[str, list[float]] = {}
    for r in runs:
        base = oracle.get((r.scenario, r.profile, r.repeat))
        if not base or r.policy == "oracle":
            continue
        diffs = [a[0] - b[0] for a, b in zip(r.per_job, base)
                 if a is not None and b is not None]
        if diffs:
            out.setdefault(r.policy, []).extend(diffs)
    return {pol: statistics.mean(v) for pol, v in out.items()}


def render_markdown(all_runs: list[RunResult], args) -> str:
    lines = []
    lines.append("# Waypoint router benchmark")
    lines.append("")
    lines.append(f"- scale: {args.scale}x time compression | requests/run: {args.requests} "
                 f"| repeats: {args.repeats} | seed base: {args.seed_base} "
                 f"| wake_faster_after: {args.wake_after}")
    lines.append("- durations converted back to real-second equivalents")
    lines.append("- regret = mean per-job completion penalty vs oracle (negative = better than oracle, "
                 "possible when queue luck favours a policy)")
    lines.append("")
    groups: dict[tuple, list[RunResult]] = {}
    for r in all_runs:
        groups.setdefault((r.scenario, r.profile), []).append(r)
    for (scenario, profile), runs in groups.items():
        summary = summarize(runs)
        regret = regret_vs_oracle(runs)
        lines.append(f"## {scenario} / {profile}")
        lines.append("")
        lines.append("| policy | mean done (s) | p95 done (s) | mean wait (s) | p95 wait (s) | "
                     "max wait (s) | regret vs oracle (s) | loads | loaded time (s) | errors |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        order = [p for p in POLICIES if p in summary]
        for pol in order:
            s = summary[pol]
            rg = regret.get(pol)
            rg_s = f"{rg:+.2f}" if rg is not None else "-"
            lines.append(f"| {pol} | {s['mean_done_s']:.2f} | {s['p95_done_s']:.2f} | "
                         f"{s['mean_wait_s']:.2f} | {s['p95_wait_s']:.2f} | "
                         f"{s['max_wait_s']:.2f} | {rg_s} | {s['loads']} | "
                         f"{s['loaded_time_s']:.0f} | {s['errors']} |")
        lines.append("")
    return "\n".join(lines)


async def main_async(args):
    scenarios = args.scenarios.split(",") if args.scenarios else list(SCENARIOS)
    profiles = args.profiles.split(",") if args.profiles else PROFILES
    policies = args.policies.split(",") if args.policies else POLICIES
    for s in scenarios:
        if s not in SCENARIOS:
            raise SystemExit(f"unknown scenario {s}")
    all_runs: list[RunResult] = []
    combos = [(s, p) for s in scenarios for p in profiles]
    total = len(combos) * len(policies) * args.repeats
    done = 0
    for scenario, profile in combos:
        for rep in range(args.repeats):
            # deterministic per (scenario, profile, repeat): no PYTHONHASHSEED salt
            seed = args.seed_base + rep * 1000 + zlib.crc32(f"{scenario}|{profile}".encode()) % 997
            for pol in policies:
                t0 = time.time()
                r = await run_one(pol, scenario, profile, args.requests, args.scale, seed, rep,
                                  wake_after=args.wake_after,
                                  burst_pause_s=args.burst_pause_s,
                                  burst_size=args.burst_size,
                                  intra_gap_s=args.intra_gap_s)
                done += 1
                err = f" ERRORS={r.errors}" if r.errors else ""
                print(f"[{done}/{total}] {scenario}/{profile} {pol} rep{rep}: "
                      f"mean {r.mean_done_s:.2f}s wait {r.mean_wait_s:.2f}s "
                      f"wall {r.wall_s:.1f}s ({time.time()-t0:.1f}s real){err}", flush=True)
                all_runs.append(r)
    md = render_markdown(all_runs, args)
    print()
    print(md)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"wrote {args.out}")
    if args.json_out:
        raw = [{"policy": r.policy, "scenario": r.scenario, "profile": r.profile,
                "repeat": r.repeat, **{k: getattr(r, k) for k in
                ("n", "mean_done_s", "p95_done_s", "mean_wait_s", "p95_wait_s",
                 "max_wait_s", "wall_s", "loads", "loaded_time_s", "errors",
                 "error_kinds", "per_job", "wake_events")}} for r in all_runs]
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=1)
        print(f"wrote {args.json_out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenarios", default="", help="comma list; default all")
    ap.add_argument("--profiles", default="", help="comma list; default all")
    ap.add_argument("--policies", default="", help="comma list; default all")
    ap.add_argument("--requests", type=int, default=150)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--scale", type=float, default=50.0, help="time compression factor")
    ap.add_argument("--seed-base", type=int, default=20261221)
    ap.add_argument("--wake-after", type=int, default=0,
                    help="Settings.wake_faster_after for the run (0 = off)")
    ap.add_argument("--burst-pause-s", type=float, default=0.0,
                    help="fixed sim-second pause between burst groups, or "
                         "between sequential jobs; 0 = derive from TARGET_LOAD "
                         "(dense bursts) / no gap (sequential)")
    ap.add_argument("--burst-size", type=int, default=4,
                    help="requests per burst group (burst profile)")
    ap.add_argument("--intra-gap-s", type=float, default=0.0,
                    help="sim-second spacing between requests inside a burst "
                         "group (0 = simultaneous)")
    ap.add_argument("--out", default=os.path.join(_ROOT, "verify", "bench_router.md"))
    ap.add_argument("--json-out", default=os.path.join(_ROOT, "verify", "bench_router.json"))
    ap.add_argument("--quick", action="store_true",
                    help="smoke: close/mixed only, 60 requests, 1 repeat")
    args = ap.parse_args()
    if args.quick:
        args.scenarios = "close"
        args.profiles = "mixed"
        args.requests = 60
        args.repeats = 1
        args.out = os.path.join(_ROOT, "verify", "bench_router_quick.md")
        args.json_out = ""
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()