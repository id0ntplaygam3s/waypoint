"""Engine-reported occupancy (wp/occupancy.py): parsing the /metrics live
block, the freshness gate, the poller's fail-safe rules, and the router
integration - a box busy with traffic that bypassed the gateway must not
read as a free slot. The last section drives a live Waypoint server
against a fake engine with real direct traffic (the slot-blindness
scenario, end to end)."""
import asyncio
import time

import httpx
import pytest

from conftest import mk_job, mk_state
from wp.backends import InFlightHandle, State
from wp.config import Backend, Config, Settings
from wp.occupancy import (OccupancyMonitor, busy_now, live_now,
                          metrics_url, parse_live, parked_now)
from wp.router import Router
from wp.stats import Learner


# ---------- parsing ----------

def test_parse_live_strata_shapes():
    """The live-fleet contract, verified against s1 (Strata 0.1.79 /metrics,
    2026-12): state is the processing indicator, queued counts WAITING jobs
    only - the one in process is never in queued."""
    # unloaded: nothing running
    r = parse_live({"live": {"state": "unloaded", "queued": 0}})
    assert r.busy == 0 and r.state == "unloaded"
    # loaded, idle
    r = parse_live({"live": {"state": "idle", "queued": 0}})
    assert r.busy == 0
    # a job in process (the generating shape carries the live fields)
    r = parse_live({"live": {"state": "generating", "queued": 0,
                             "phase": "thinking", "generated": 211,
                             "elapsed_s": 3.0, "tok_s": 85.3}})
    assert r.busy == 1
    # ...plus a waiter: direct traffic shows up in queued the moment it
    # arrives (verified live: a second request sent straight at a busy
    # engine flips queued 0 -> 1)
    r = parse_live({"live": {"state": "generating", "queued": 1}})
    assert r.busy == 2


def test_parse_live_unknown_state_counts_busy():
    """An engine saying it is doing SOMETHING must never read as free;
    a stuck exotic state expires on its own via the freshness gate."""
    assert parse_live({"live": {"state": "draining", "queued": 0}}).busy == 1
    # no state at all but a queue: the queue alone is proof of work
    assert parse_live({"live": {"queued": 2}}).busy == 2


def test_parse_live_asleep_is_idle_not_busy():
    """Basalt's parked state (idle-sleep): the engine says "asleep" and
    its own slots block agrees (active=0, queued=0) - verified live on a
    parked box 2027-01-01. A parked engine is not doing work: busy 0, no
    progress strip (the tile keeps its sparkline), and the router may
    dispatch to it (it wakes itself on the next request). "loading" must
    stay busy - waking IS work."""
    r = parse_live({"live": {"state": "asleep", "queued": 0,
                             "slots": {"total": 1, "active": 0,
                                       "queue_depth": 0},
                             "kv": {"used_tokens": 0,
                                    "capacity_tokens": 131072}}})
    assert r.busy == 0
    assert r.state == "asleep"
    assert r.progress is None
    assert parse_live({"live": {"state": "loading", "queued": 0}}).busy == 1


def test_parse_live_slots_block_fallback():
    """Shapes reporting live.slots instead of a flat state string."""
    r = parse_live({"live": {"slots": {"total": 1, "active": 1,
                                       "queue_depth": 1}}})
    assert r.busy == 2
    r = parse_live({"live": {"slots": {"total": 1, "active": 0,
                                       "queue_depth": 0}}})
    assert r.busy == 0
    # a flat state string wins over the block when both are present
    r = parse_live({"live": {"state": "idle", "queued": 0,
                             "slots": {"active": 9}}})
    assert r.busy == 0


def test_parse_live_junk_is_no_reading_or_no_count():
    """One bad field must not poison the reading, and a body with no
    occupancy at all must parse to None - never a verdict."""
    assert parse_live(None) is None
    assert parse_live("llama_cpp_server...") is None    # junk stays junk
    assert parse_live({}) is None                       # no live block
    assert parse_live({"live": "busy"}) is None
    # junk counts read as zero; the rest of the reading stands
    assert parse_live({"live": {"state": "generating",
                                "queued": True}}).busy == 1   # bool != count
    assert parse_live({"live": {"state": "generating",
                                "queued": -3}}).busy == 1
    r = parse_live({"live": {"state": "", "queued": 0}})
    assert r.busy == 0 and r.state is None              # empty: no state


def test_parse_live_median_duration():
    """The requests log (rolling window of COMPLETED jobs, newest first on
    the real engines) feeds the median the router prices invisible work
    with."""
    body = {"live": {"state": "idle", "queued": 0},
            "requests": [{"duration_s": 2.0}, {"duration_s": 8.0},
                         {"duration_s": 4.0}]}
    assert parse_live(body).median_dur_s == 4.0
    # junk durations are filtered, not fatal
    body["requests"] = [{"duration_s": True}, {"duration_s": -1},
                        {"nope": 1}, "junk", {"duration_s": 6.0}]
    assert parse_live(body).median_dur_s == 6.0
    # no evidence yet -> None (the router falls back to its default job size)
    assert parse_live({"live": {"state": "idle"}}).median_dur_s is None
    assert parse_live({"live": {"state": "idle"},
                       "requests": []}).median_dur_s is None


def test_parse_live_progress_fields():
    """The engine's CURRENT-job fields ride along with the busy count and
    become the dashboard's progress strip. Shapes verified live 2026-12:
    Strata reports prompt_read/prompt_total/max_tokens/phase while a job
    runs; absent or null fields are omitted, never guessed."""
    r = parse_live({"live": {"state": "reading", "queued": 0,
                             "phase": "reading the prompt",
                             "prompt_tokens": 93072, "prompt_read": 72681,
                             "prompt_total": 93072, "generated": 0,
                             "max_tokens": 32768, "elapsed_s": 39.0,
                             "tok_s": None, "prefill_tok_s_mean": 1860.6}})
    assert r.busy == 1
    p = r.progress
    assert p["phase"] == "reading the prompt"
    assert p["queued"] == 0
    assert p["prompt_read"] == 72681 and p["prompt_total"] == 93072
    assert p["prompt_tokens"] == 93072
    assert p["generated"] == 0 and p["max_tokens"] == 32768
    assert p["elapsed_s"] == 39.0 and p["prefill_tok_s"] == 1860.6
    assert "tok_s" not in p               # null reported: the field does not ride


def test_parse_live_progress_kv():
    """Basalt-shape engines report KV-cache occupancy for the current job
    (live-verified 2026-12-31): kv = {used_tokens, capacity_tokens}. The
    context bar is a ratio - both halves or neither rides along, and junk
    inside the block is dropped without poisoning the rest."""
    r = parse_live({"live": {"state": "answering", "queued": 0,
                             "generated": 143, "max_tokens": 512,
                             "kv": {"used_tokens": 366,
                                    "capacity_tokens": 131072}}})
    p = r.progress
    assert p["kv_used"] == 366 and p["kv_cap"] == 131072
    # half a ratio: capacity absent -> neither field rides
    r2 = parse_live({"live": {"state": "answering",
                              "kv": {"used_tokens": 366}}})
    assert "kv_used" not in r2.progress and "kv_cap" not in r2.progress
    # junk inside the block: dropped, the rest of the reading stands
    r3 = parse_live({"live": {"state": "answering", "generated": 7,
                              "kv": {"used_tokens": -1,
                                     "capacity_tokens": "huge"}}})
    assert "kv_used" not in r3.progress and "kv_cap" not in r3.progress
    assert r3.progress["generated"] == 7


def test_parse_live_progress_generating():
    r = parse_live({"live": {"state": "generating", "queued": 2,
                             "phase": "thinking", "generated": 211,
                             "max_tokens": 512, "elapsed_s": 3.0,
                             "tok_s": 85.3}})
    assert r.busy == 3                    # 1 in process + 2 waiting
    p = r.progress
    assert p["generated"] == 211 and p["queued"] == 2
    assert p["tok_s"] == 85.3 and p["elapsed_s"] == 3.0
    assert p["phase"] == "thinking"


def test_parse_live_progress_none_when_idle():
    """No active work -> no progress dict: the tile keeps its sparkline."""
    assert parse_live({"live": {"state": "idle",
                                "queued": 0}}).progress is None
    assert parse_live({"live": {"state": "unloaded",
                                "queued": 0}}).progress is None
    # the Basalt idle shape: nulls plus slot/kv blocks are not work
    r = parse_live({"live": {"state": "idle", "prompt_tokens": None,
                             "generated": None, "elapsed_s": None,
                             "tok_s": None, "phase": None, "queued": 0,
                             "slots": {"total": 1, "active": 0,
                                       "queue_depth": 0}}})
    assert r.progress is None


def test_parse_live_progress_queued_only():
    """A waiting job with nothing in process still reads as work (the
    router pumps it): the strip shows the queue, no bar."""
    r = parse_live({"live": {"state": "idle", "queued": 2}})
    assert r.busy == 2
    assert r.progress == {"queued": 2}


def test_parse_live_progress_junk_is_dropped():
    """One bad field must not poison the reading: junk numerics are
    omitted, good ones survive, nothing raises."""
    r = parse_live({"live": {"state": "generating", "queued": "3",
                             "phase": 123, "generated": "x",
                             "elapsed_s": -1, "tok_s": True,
                             "max_tokens": 0, "prompt_read": 10,
                             "prompt_total": None}})
    p = r.progress
    assert p is not None and r.busy == 1  # junk queued count reads 0
    assert p["queued"] == 0
    assert "phase" not in p and "generated" not in p
    assert "elapsed_s" not in p and "tok_s" not in p
    assert "max_tokens" not in p          # 0 is not a usable denominator
    assert p["prompt_read"] == 10


def test_metrics_url_strips_v1():
    st = mk_state("a")
    assert metrics_url(st) == "http://a.test/metrics"


# ---------- the freshness gate ----------

def test_busy_now_gates_on_age():
    """A reading older than 3 poll intervals is missed-cycle territory:
    it counts as no reading (0), exactly the pre-feature answer."""
    st = mk_state("a")
    st.occ_busy = 3
    st.occ_seen = time.time()
    assert busy_now(st, 2.0) == 3            # fresh
    st.occ_seen = time.time() - 5.0          # 2.5 intervals: still fresh
    assert busy_now(st, 2.0) == 3
    st.occ_seen = time.time() - 7.0          # past 3 intervals: stale
    assert busy_now(st, 2.0) == 0
    # polling off / never polled: always 0, whatever the fields say
    assert busy_now(st, 0.0) == 0
    never = mk_state("b")
    never.occ_busy = 2
    assert busy_now(never, 2.0) == 0         # occ_seen is None


def test_live_now_gates_on_age():
    """The progress strip rides the SAME freshness gate as busy_now: a
    stale reading would show work that may have ended minutes ago."""
    st = mk_state("a")
    st.occ_live = {"generated": 5}
    st.occ_seen = time.time()
    assert live_now(st, 2.0) == {"generated": 5}          # fresh
    st.occ_seen = time.time() - 7.0                       # past 3 intervals
    assert live_now(st, 2.0) is None
    assert live_now(st, 0.0) is None                      # polling off
    never = mk_state("b")
    never.occ_live = {"generated": 5}
    assert live_now(never, 2.0) is None                   # never polled
    # an idle engine publishes None: nothing to show even when fresh
    st.occ_seen = time.time()
    st.occ_live = None
    assert live_now(st, 2.0) is None


def test_parked_now_gates_on_age():
    """The parked flag (the chip's Asleep vocabulary) rides the SAME
    freshness gate as busy_now(): polling off, never polled or a stale
    reading all read False - the chip degrades to today's Ready."""
    st = mk_state("a")
    st.occ_state = "asleep"
    st.occ_seen = time.time()
    assert parked_now(st, 2.0) is True            # fresh
    st.occ_seen = time.time() - 7.0               # past 3 intervals: stale
    assert parked_now(st, 2.0) is False
    assert parked_now(st, 0.0) is False           # polling off
    st.occ_state = "idle"
    st.occ_seen = time.time()
    assert parked_now(st, 2.0) is False           # idle is not parked
    st.occ_state = "loading"
    assert parked_now(st, 2.0) is False           # waking is work
    never = mk_state("b")
    never.occ_state = "asleep"
    assert parked_now(never, 2.0) is False        # occ_seen is None


# ---------- the poller ----------

class _StubClient:
    """Minimal httpx-shaped stub: queued (status, body) replies per call."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def get(self, url, headers=None):
        self.calls.append((url, headers))
        status, body = self.replies.pop(0) if self.replies else (200, None)
        if isinstance(body, Exception):
            raise body
        if body is None:
            return httpx.Response(status, text="not json")
        return httpx.Response(status, json=body)


async def _poll_with(mon, st, *replies):
    mon._client = _StubClient(*replies)
    await mon._poll(st)


def test_watched_filter_skips_manual_disable_and_offline():
    """The user's enabled=False wins, and a dead box is not polled."""
    mon = OccupancyMonitor({}, interval=5.0)
    off = mk_state("off", enabled=False)
    dead = mk_state("dead")
    dead.state = State.OFFLINE
    quiet = mk_state("quiet")
    mon.states = {"off": off, "dead": dead, "quiet": quiet}
    assert [st.id for st in mon._watched()] == ["quiet"]


async def test_poll_sends_the_backend_key_as_bearer():
    mon = OccupancyMonitor({}, interval=5.0)
    st = mk_state("a", api_key="sekrit")
    await _poll_with(mon, st, (200, {"live": {"state": "idle", "queued": 0}}))
    url, headers = mon._client.calls[0]
    assert url == "http://a.test/metrics"
    assert headers == {"Authorization": "Bearer sekrit"}


async def test_reading_lands_on_state():
    mon = OccupancyMonitor({}, interval=5.0)
    st = mk_state("a")
    await _poll_with(mon, st,
                     (200, {"live": {"state": "generating", "queued": 1},
                            "requests": [{"duration_s": 4.0}]}))
    assert st.occ_busy == 2
    assert st.occ_state == "generating"
    assert st.occ_seen is not None
    assert st.occ_median_s == 4.0
    # the current-job fields publish too: busy via processing + queue, no
    # job detail in this shape, so only the queue count rides
    assert st.occ_live == {"queued": 1}


async def test_parked_reading_publishes_idle():
    """A parked engine (Basalt "asleep") publishes busy 0 and no strip,
    and the parked flag lights up: the box stays dispatchable while the
    card honestly says Asleep."""
    mon = OccupancyMonitor({}, interval=5.0)
    st = mk_state("a")
    await _poll_with(mon, st,
                     (200, {"live": {"state": "asleep", "queued": 0,
                                     "slots": {"total": 1, "active": 0,
                                               "queue_depth": 0},
                                     "kv": {"used_tokens": 0,
                                            "capacity_tokens": 131072}}}))
    assert st.occ_busy == 0
    assert st.occ_state == "asleep"
    assert st.occ_live is None
    assert parked_now(st, 5.0) is True


async def test_unreadable_polls_keep_the_last_reading():
    """401, Prometheus text, junk body, dead box: silence is not a verdict.
    The last reading stays for display; busy_now()'s age gate decides
    whether routing may still act on it."""
    mon = OccupancyMonitor({}, interval=5.0)
    st = mk_state("a")
    await _poll_with(mon, st,
                     (200, {"live": {"state": "generating", "queued": 0}}))
    assert st.occ_busy == 1
    await _poll_with(mon, st,
                     (401, {"error": "no"}),           # wrong/rotated key
                     (200, "metric_name total 1"),     # Prometheus text
                     (200, {"no_live": True}),         # shape not recognised
                     (httpx.ConnectError, None))       # dead box
    assert st.occ_busy == 1                           # last reading kept
    assert st.occ_state == "generating"


async def test_on_change_fires_after_publish_and_only_on_moves():
    """The callback re-pumps the router, so it must observe the UPDATED
    reading (never the pre-update one), and it fires on every move - up
    or down: a drained engine has to release waiters."""
    seen = []

    def cb(bid, busy, state):
        seen.append((bid, busy, state, st.occ_busy, st.occ_seen is not None))

    mon = OccupancyMonitor({}, interval=5.0, on_change=cb)
    st = mk_state("a")
    await _poll_with(mon, st,
                     (200, {"live": {"state": "generating", "queued": 0}}))
    assert seen == [("a", 1, "generating", 1, True)]   # published, not stale
    # same reading again: no move, no callback
    await _poll_with(mon, st,
                     (200, {"live": {"state": "generating", "queued": 0}}))
    assert len(seen) == 1
    # drain: fires, with the updated fields visible to the callback
    await _poll_with(mon, st, (200, {"live": {"state": "idle", "queued": 0}}))
    assert seen[-1] == ("a", 0, "idle", 0, True)


# ---------- router integration ----------

def _mk_router(states, tmp_path, **settings_kw):
    cfg = Config(settings=Settings(**settings_kw),
                 backends=[st.backend for st in states.values()])
    return Router(cfg, states, Learner(str(tmp_path / "stats.db")))


def _loaded(bid="s1", **kw):
    st = mk_state(bid, **kw)
    st.state = State.ONLINE_LOADED
    return st


def test_direct_traffic_fills_the_box(tmp_path):
    """The slot-blindness bug, unit scale: an engine busy with a job
    nobody dispatched through Waypoint must not read as a free slot, and
    its residue must not price as "ready now"."""
    st = _loaded(slots=1)
    st.occ_busy = 1
    st.occ_state = "generating"
    st.occ_seen = time.time()
    r = _mk_router({"s1": st}, tmp_path, occupancy_interval_s=2.0)
    assert r._full(st)
    br = r._backend_eta(st, mk_job("r1"))
    # no engine evidence yet: the router's default job size stands in
    # (output_len_default 400 / seed 100 tok/s = 4 s), never 0
    assert br.queue_wait == pytest.approx(4.0)
    assert br.reason != "ready now"


def test_invisible_work_priced_by_engine_evidence(tmp_path):
    """With the engine's own recent durations, the invisible job is
    priced by what jobs on this box actually take."""
    st = _loaded(slots=1)
    st.occ_busy = 1
    st.occ_seen = time.time()
    st.occ_median_s = 7.5
    r = _mk_router({"s1": st}, tmp_path, occupancy_interval_s=2.0)
    br = r._backend_eta(st, mk_job("r1"))
    assert br.queue_wait == pytest.approx(7.5)


def test_waypoint_job_is_not_double_counted(tmp_path):
    """The engine counts a Waypoint-dispatched job too: busy is
    max(own in-flight, engine), never the sum. One live handle plus the
    engine reporting that same job = ONE busy slot, and the residue
    prices the handle, not an extra invisible job."""
    st = _loaded(slots=1)
    st.occ_busy = 1                          # the engine's view of OUR job
    st.occ_seen = time.time()
    st.occ_median_s = 30.0                   # would dominate if counted
    h = InFlightHandle(rid="r0", dispatched_at=time.time() - 2.0,
                       eta_total_s=10.0)
    st.active.append(h)
    r = _mk_router({"s1": st}, tmp_path, occupancy_interval_s=2.0)
    assert r._full(st)                       # 1 handle + 1 engine = full
    # pin "now" 2 s after dispatch so the residue is exactly the remainder
    br = r._backend_eta(st, mk_job("r1"), now=h.dispatched_at + 2.0)
    assert br.queue_wait == pytest.approx(8.0)   # the handle's prediction


def test_free_capacity_beyond_waypoint_jobs_is_not_priced(tmp_path):
    """A multi-slot box with engine-busy below the slot count has real
    free capacity: a new job starts immediately, no phantom queue."""
    st = _loaded(slots=4)
    st.occ_busy = 2
    st.occ_seen = time.time()
    st.occ_median_s = 30.0
    r = _mk_router({"s1": st}, tmp_path, occupancy_interval_s=2.0)
    assert not r._full(st)
    br = r._backend_eta(st, mk_job("r1"))
    assert br.queue_wait == 0.0


def test_stale_reading_degrades_to_the_old_picture(tmp_path):
    """A reading older than the freshness window counts as nothing: the
    box prices exactly like the pre-feature router."""
    st = _loaded(slots=1)
    st.occ_busy = 1
    st.occ_state = "generating"
    st.occ_seen = time.time() - 30.0         # long dead
    r = _mk_router({"s1": st}, tmp_path, occupancy_interval_s=2.0)
    assert not r._full(st)
    br = r._backend_eta(st, mk_job("r1"))
    assert br.queue_wait == 0.0
    assert br.reason == "ready now"


def test_feature_off_is_the_old_behavior(tmp_path):
    """occupancy_interval_s=0 (the default): no reading is ever
    actionable, however the state fields are filled."""
    st = _loaded(slots=1)
    st.occ_busy = 3
    st.occ_seen = time.time()
    r = _mk_router({"s1": st}, tmp_path)     # default Settings: interval 0
    assert not r._full(st)
    br = r._backend_eta(st, mk_job("r1"))
    assert br.queue_wait == 0.0
    assert br.reason == "ready now"


def test_best_free_slot_skips_occupancy_full_boxes(tmp_path):
    """The divert escape must not land on a box that only LOOKS free to
    Waypoint: engine-reported busy counts as full even with zero handles."""
    busy = _loaded("busy", slots=1, seed_decode_tps=1000.0)
    busy.occ_busy = 1
    busy.occ_seen = time.time()
    busy.occ_median_s = 0.2                  # fast box, tiny invisible job:
    free = _loaded("free", slots=1)          # scores BETTER than free...
    r = _mk_router({"busy": busy, "free": free}, tmp_path,
                   occupancy_interval_s=2.0)
    scores = {x.backend_id: x.total for x in r.score_all(mk_job("r1"))}
    assert scores["busy"] < scores["free"], "precondition: busy scores better"
    br = r._best_free_slot(mk_job("r1"))
    assert br is not None and br.backend_id == "free"


def test_parked_engine_reads_free_to_the_router(tmp_path):
    """The latent starvation bug, unit scale: a parked Basalt (idle-sleep)
    must not look FULL. The engine's own slots block agrees (active=0,
    queued=0) and it wakes itself on the next request - so the router
    dispatches to it instead of starving the only parked box."""
    st = _loaded(slots=1)
    st.occ_busy = 0
    st.occ_state = "asleep"
    st.occ_seen = time.time()
    r = _mk_router({"s1": st}, tmp_path, occupancy_interval_s=2.0)
    assert not r._full(st)
    br = r._backend_eta(st, mk_job("r1"))
    assert br.queue_wait == 0.0
    assert br.reason == "ready now"


def test_config_loads_the_setting(tmp_path):
    """The door: a hand-edited config.json key lands as a float; absent
    keeps the off default."""
    cfg = Config.from_dict({"settings": {"occupancy_interval_s": 5}})
    assert cfg.settings.occupancy_interval_s == 5.0
    assert Settings().occupancy_interval_s == 0.0


# ---------- end-to-end: direct traffic inside a live server ----------

API_KEY = "test-key-123456"
MODEL = "fake-model"


def _make_cfg(handle, **settings_kw):
    s = Settings(api_keys=[API_KEY], default_model=MODEL,
                 probe_interval_s=0.3, probe_timeout_s=0.9,
                 occupancy_interval_s=0.15)
    for k, v in settings_kw.items():
        setattr(s, k, v)
    return Config(settings=s, backends=[
        Backend(id="s1", name="s1", base_url=handle.base_url + "/v1",
                models=[MODEL], slots=1, seed_decode_tps=100,
                seed_prefill_tps=2000)])


def _client(base):
    return httpx.AsyncClient(trust_env=False, timeout=20, base_url=base)


def _chat(max_tokens=8):
    return {"model": MODEL, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "hi"}]}


async def _wait_status(c, bid, predicate, timeout=6.0):
    """Poll /_status until the backend entry satisfies predicate."""
    deadline = time.time() + timeout
    entry = {}
    while time.time() < deadline:
        entry = (await c.get("/_status")).json()["backends"][bid]
        if predicate(entry):
            return entry
        await asyncio.sleep(0.05)
    raise AssertionError(f"occupancy condition never reached for {bid}: "
                         f"{entry}")


async def test_e2e_direct_traffic_is_visible_and_holds_the_box(
        fake_launcher, waypoint_launcher, tmp_path):
    """The whole point, end to end: a client talks STRAIGHT to the engine
    (bypassing Waypoint entirely), the poller sees it, the router refuses
    to dispatch into the busy box until the engine drains - and the
    waiter is served, not shed."""
    eng = fake_launcher(decode_tps=8)        # ~4 s for a 32-token job
    cfg = _make_cfg(eng)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    hdrs = {"Authorization": f"Bearer {API_KEY}"}
    async with _client(base) as c, _client(eng.base_url) as direct:
        # direct traffic, bypassing waypoint entirely
        job = asyncio.create_task(
            direct.post("/v1/chat/completions",
                        json=_chat(32), headers=hdrs))
        await asyncio.sleep(0.5)             # it is generating by now
        st = await _wait_status(c, "s1", lambda e: e["occ_busy"] >= 1)
        assert st["occ_state"] == "generating"
        # the engine's current-job fields ride /_status as occ_live:
        # validated, bounded by the job's token estimate, no cap guessed
        lv = st["occ_live"]
        assert isinstance(lv, dict)
        assert lv["queued"] == 0
        assert 0 <= lv["generated"] <= 32
        assert lv["elapsed_s"] >= 0
        # the raw picture rides the public view too
        view = (await c.get("/_view")).json()
        b0 = view["backend_list"][0]
        assert b0["occ_busy"] >= 1 and b0["occ_state"] == "generating"
        assert b0["occ_seen"] is not None

        # a gateway request during the busy window waits for a slot
        # instead of being dispatched into the engine's queue
        t0 = time.time()
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        waited = time.time() - t0
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "s1"
        assert waited >= 1.0, "dispatched into a box the engine reported busy"

        await job                            # direct job completes
        st = await _wait_status(c, "s1", lambda e: e["occ_busy"] == 0)
        assert st["occ_state"] in ("idle", "unloaded")
        assert st["occ_live"] is None        # drained: no work to show


async def test_e2e_parked_engine_stays_dispatchable_and_flags_asleep(
        fake_launcher, waypoint_launcher, tmp_path):
    """0.8.17 end to end: the engine reports live.state="asleep" (Basalt's
    parked word) while /health still says loaded. The status feed carries
    asleep_now (the chip says Asleep), the box reads busy 0 (no strip -
    the tile keeps its sparkline) AND a gateway request still dispatches
    to it: a parked engine wakes on request, it is not full. Clearing the
    lever returns the flag to False on the next poll."""
    eng = fake_launcher(decode_tps=64)
    cfg = _make_cfg(eng)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    hdrs = {"Authorization": f"Bearer {API_KEY}"}
    async with _client(base) as c, _client(eng.base_url) as direct:
        await direct.post("/_lever", json={"state_override": "asleep"})
        st = await _wait_status(c, "s1", lambda e: e.get("asleep_now") is True)
        assert st["occ_busy"] == 0
        assert st["occ_state"] == "asleep"
        assert st["occ_live"] is None        # no strip: sparkline stays
        # the public view carries the flag too
        view = (await c.get("/_view")).json()
        assert view["backend_list"][0]["asleep_now"] is True
        # and the box is dispatchable: parked is not full
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "s1"
        # wake: the lever clears, the flag drops on the next poll
        await direct.post("/_lever", json={"state_override": None})
        st = await _wait_status(c, "s1", lambda e: e.get("asleep_now") is False)
        assert st["occ_state"] in ("idle", "generating")


async def test_e2e_feature_off_keeps_the_slot_blind_picture(
        fake_launcher, waypoint_launcher, tmp_path):
    """Opt-in means opt-in: with the interval at 0 (the default) the
    /metrics live block is never read - direct traffic stays invisible
    and routing behaves exactly as before the feature."""
    eng = fake_launcher(decode_tps=8)
    cfg = _make_cfg(eng, occupancy_interval_s=0.0)
    base, appobj = waypoint_launcher(cfg, str(tmp_path / "db.sqlite"),
                                     str(tmp_path / "config.json"))
    hdrs = {"Authorization": f"Bearer {API_KEY}"}
    async with _client(base) as c, _client(eng.base_url) as direct:
        job = asyncio.create_task(
            direct.post("/v1/chat/completions",
                        json=_chat(32), headers=hdrs))
        await asyncio.sleep(0.6)             # mid-generation, several polls
        st = (await c.get("/_status")).json()["backends"]["s1"]
        assert st["occ_busy"] == 0
        assert st["occ_state"] is None
        assert st["occ_seen"] is None        # /metrics never polled
        await job
        # and the gateway still serves normally once the engine is clear
        r = await c.post("/v1/chat/completions", json=_chat(), headers=hdrs)
        assert r.status_code == 200
        assert r.headers["x-waypoint-backend"] == "s1"