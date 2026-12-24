"""Shared fixtures + helpers for the Waypoint test suite.

Backends under test are the fake engine (tests/fake_backend.py) served over
real local HTTP (uvicorn threads on ephemeral ports), so streaming, SSE,
cancellation and connection failures behave exactly like the real machines.
"""
import os
import socket
import sys
import threading
import time

import pytest
import uvicorn

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fake_backend import build_app, make_engine  # noqa: E402

from wp.backends import BackendState  # noqa: E402
from wp.config import Backend, Config, Settings  # noqa: E402
from wp.router import Job, Router  # noqa: E402
from wp.stats import Learner  # noqa: E402


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ---------- object helpers ----------

def mk_state(bid: str, **kw) -> BackendState:
    defaults = dict(id=bid, name=bid, base_url=f"http://{bid}.test/v1",
                    models=["m"], slots=1, seed_decode_tps=100.0,
                    seed_prefill_tps=2000.0)
    defaults.update(kw)
    return BackendState(backend=Backend(**defaults))


def mk_job(rid: str, model: str = "m", out: float = 50.0, **kw) -> Job:
    kw.setdefault("input_tokens", 100)
    return Job(rid=rid, output_pred=out, model=model, **kw)


def mk_router(states: dict, tmp_path, **rkw) -> Router:
    cfg = Config(settings=Settings(), backends=[st.backend for st in states.values()])
    learner = Learner(str(tmp_path / "stats.db"))
    return Router(cfg, states, learner, **rkw)


def mk_proxy(states: dict, tmp_path, prober=None, **settings_kw):
    from wp.proxy import Proxy
    settings = Settings(**settings_kw)
    cfg = Config(settings=settings,
                 backends=[st.backend for st in states.values()])
    learner = Learner(str(tmp_path / "stats.db"))
    router = Router(cfg, states, learner,
                    max_queue_wait_s=settings.queue_max_wait_s,
                    divert_wait_s=settings.divert_wait_s,
                    divert_slop=settings.divert_slop,
                    queue_deadline_margin=settings.queue_deadline_margin,
                    queue_ceiling_s=settings.queue_ceiling_s,
                    queue_stall_limit_s=settings.queue_stall_limit_s)
    return Proxy(cfg, states, router, learner, prober=prober)


# ---------- fixtures ----------

class FakeBackendHandle:
    def __init__(self, base_url: str, engine):
        self.base_url = base_url
        self.engine = engine

    async def lever(self, client, **patch):
        r = await client.post(self.base_url + "/_lever", json=patch)
        r.raise_for_status()
        return r.json()

    async def state(self, client):
        r = await client.get(self.base_url + "/_state")
        return r.json()


def _serve(app) -> tuple:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    assert server.started, "server failed to start"
    return server, thread, f"http://127.0.0.1:{port}"


@pytest.fixture
def fake_launcher():
    """Launch fake backends (real HTTP). kwargs go to make_engine()."""
    running = []

    def launch(**kwargs) -> FakeBackendHandle:
        engine, cfg = make_engine(**kwargs)
        server, thread, base = _serve(build_app(cfg, engine))
        running.append((server, thread))
        return FakeBackendHandle(base, engine)

    yield launch
    for server, thread in running:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture
async def http_client():
    import httpx
    async with httpx.AsyncClient(trust_env=False, timeout=30) as c:
        yield c


@pytest.fixture
def waypoint_launcher():
    """Launch a full Waypoint app (real HTTP, prober included).
    Returns launch(config, db_path, config_path) -> (base_url, App object)."""
    running = []

    def launch(config: Config, db_path: str, config_path: str) -> tuple:
        from wp.server import App
        appobj = App(config, db_path)
        appobj._config_path = config_path
        server, thread, base = _serve(appobj.app)
        running.append((server, thread))
        return base, appobj

    yield launch
    for server, thread in running:
        server.should_exit = True
        thread.join(timeout=5)
