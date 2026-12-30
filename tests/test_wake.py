import asyncio

import pytest

from wp.backends import BackendState, State
from wp.config import Backend, Config, Settings
from wp.router import Job, Router
from wp.stats import Learner


def _router(after):
    backends = [
        Backend(id="fast", name="fast", base_url="http://fast.invalid/v1",
                seed_decode_tps=270, seed_prefill_tps=1600,
                seed_cold_load_s=20, idle_unload_s=900),
        Backend(id="slow", name="slow", base_url="http://slow.invalid/v1",
                seed_decode_tps=85, seed_prefill_tps=900,
                seed_cold_load_s=3, idle_unload_s=900)]
    states = {b.id: BackendState(b) for b in backends}
    for st in states.values():
        st.state = State.ONLINE_IDLE
    cfg = Config(settings=Settings(wake_faster_after=after), backends=backends)
    router = Router(cfg, states, Learner(":memory:"))
    woken = []

    async def waker(bid, model):
        woken.append(bid)
        states[bid].state = State.ONLINE_LOADED
        return True

    router.waker = waker
    return router, woken


async def _send(router, i):
    job = Job(rid=str(i), input_tokens=400, output_pred=300, model="")
    bid, *_ = await router.submit(job)
    await asyncio.sleep(0)
    await router.finish(job)
    return bid


@pytest.mark.asyncio
@pytest.mark.parametrize("after, expected", [
    (0, ["slow", "slow", "slow"]),     # off: locked onto the slow box
    (1, ["slow", "fast", "fast"]),
    (2, ["slow", "slow", "fast"]),
])
async def test_background_wake_breaks_lock_in(after, expected):
    router, woken = _router(after)
    assert [await _send(router, i) for i in range(3)] == expected
    assert woken == ([] if after == 0 else ["fast"])
