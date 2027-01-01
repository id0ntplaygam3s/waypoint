"""Auto-discovery: engine-reported facts, detected and persisted SEPARATELY
from config.json.

Two halves:
  Detected   - the store: last facts seen per backend, persisted in the same
               SQLite DB as learned stats. A detected fact never goes into
               config.json (that would pin it as a manual override behind the
               user's back); config stays exactly what the user wrote.
  Discoverer - the slow poller: fetches the engine's metadata endpoints
               (/v1/models, and llama.cpp's /props) at a leisurely cadence
               and feeds Detected. The prober's existing /health answers
               feed the same store for free (Prober.detected wiring in
               backends.py) - no extra traffic for facts health already
               carries.

Non-waking contract (verified against stock llama.cpp b13595 with
--sleep-idle-seconds, 2026-12):
  - /health, /props and /v1/models all answer from cached metadata while
    the model is SLEEPING - none of them loads the model (server log shows
    no load activity for any of the three while asleep).
  - Mid-load they answer 503 {"error":{"message":"Loading model",...}} -
    any non-200 is "skip this cycle": never a failure, never a state
    change, never a strike against the backend.
  - Endpoints an engine does not implement answer 404 - ignored silently.
  - Keyed engines guard /props and /v1/models with 401 without the Bearer
    key (/health stays open; verified on the live fleet 2026-12) - the
    Discoverer sends the backend's own key, exactly like forwarded traffic.

The verified field shapes from that test are consolidated in wp/engines.py
(the llamacpp profile's shape_notes); parse_props() and parse_models()
below document what each parser actually reads.

Priority (BackendState.eff in backends.py): manual (config file / dashboard)
> detected (here) > dataclass default. Detection only ever fills AUTO_FIELDS
the user has not pinned, and the dashboard warns when a manual value
diverges from the detected one. One extra key rides along: `family` (0.7.0,
the engine fingerprint) is display-only - stored and persisted, never read
by routing.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time

import httpx

from .backends import State
from .config import AUTO_FIELDS
from .engines import family_from_service, fingerprint

# endpoints the discoverer polls (paths appended to base / host root)
MODELS_PATH = "/models"        # appended to base_url (…/v1) - OpenAI standard
PROPS_PATH = "/props"          # host root - llama.cpp family only; 404 elsewhere

log = logging.getLogger("waypoint.discovery")


class Detected:
    """Last-detected facts per backend, persisted in the state DB.

    Mirrors the Learner pattern (stats.py): SQLite table + in-memory cache,
    persist only on change so steady-state polling writes nothing.
    """

    # family = fingerprint fact (0.7.0): not an AUTO_FIELD - display only,
    # eff() never reads it.
    FIELDS = AUTO_FIELDS + ("family",)

    def __init__(self, db_path: str):
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS detected ("
                        "backend_id TEXT PRIMARY KEY, "
                        "models TEXT, vision INTEGER, max_context INTEGER, "
                        "slots INTEGER, idle_unload_s REAL, "
                        "source TEXT, seen_at REAL, family TEXT)")
        # additive migration (stats.py pattern): DBs created before 0.7.0
        # lack the family column; ALTER keeps them working without a rewrite
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(detected)")}
        if "family" not in cols:
            self.db.execute("ALTER TABLE detected ADD COLUMN family TEXT")
        self.db.commit()
        self._cache: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        for row in self.db.execute("SELECT backend_id, models, vision, max_context, "
                                   "slots, idle_unload_s, source, seen_at, family "
                                   "FROM detected"):
            bid, models_json, vision, mc, slots, iu, source, seen, family = row
            facts: dict = {"source": source or "", "seen_at": seen or 0.0}
            if isinstance(family, str) and family.strip():
                facts["family"] = family
            if models_json:
                try:
                    m = json.loads(models_json)
                except ValueError:
                    m = None
                if isinstance(m, list):
                    facts["models"] = [str(x) for x in m if str(x)]
            if vision is not None:
                facts["vision"] = bool(vision)
            if mc:
                facts["max_context"] = int(mc)
            if slots:
                facts["slots"] = int(slots)
            if iu:
                facts["idle_unload_s"] = float(iu)
            self._cache[bid] = facts

    def get(self, backend_id: str) -> dict:
        """Current detected facts for one backend ({} when nothing detected).
        Copy - callers must not mutate the cache."""
        return dict(self._cache.get(backend_id, {}))

    def facts_for(self, backend_id: str) -> dict:
        """The store's OWN live dict for one backend (no copy): update()
        mutations are visible through this reference immediately. App hands
        it to BackendState as its zero-copy detected view."""
        return self._cache.setdefault(backend_id, {})

    def update(self, backend_id: str, facts: dict, source: str = "") -> bool:
        """Merge engine-reported facts into the store.

        Only FIELDS keys (AUTO_FIELDS + the display-only family) are
        accepted; junk values are dropped (an engine reporting garbage
        must not poison routing). Returns True when at least one value
        CHANGED - persistence happens only then, so the per-second health
        feed and the slow poller stay write-quiet.
        seen_at/source record when the values last changed.
        """
        cur = self._cache.setdefault(backend_id, {})
        changed = False
        for k, v in facts.items():
            if k not in self.FIELDS:
                continue
            v = _clean(k, v)
            if v is None or cur.get(k) == v:
                continue
            cur[k] = v
            changed = True
        if changed:
            cur["source"] = source or cur.get("source", "")
            cur["seen_at"] = time.time()
            self._persist(backend_id)
        return changed

    def purge(self, backend_id: str) -> bool:
        """Forget everything detected about one backend (admin DELETE).
        Returns True if there was anything to forget."""
        had = self._cache.pop(backend_id, None) is not None
        cur = self.db.execute("DELETE FROM detected WHERE backend_id = ?",
                              (backend_id,))
        self.db.commit()
        return had or cur.rowcount > 0

    def snapshot(self) -> dict[str, dict]:
        """All stored facts (dashboard / diagnostics)."""
        return {bid: dict(f) for bid, f in self._cache.items()}

    def _persist(self, backend_id: str) -> None:
        f = self._cache[backend_id]
        models = f.get("models")
        self.db.execute(
            "INSERT OR REPLACE INTO detected VALUES (?,?,?,?,?,?,?,?,?)",
            (backend_id,
             json.dumps(models) if models else None,
             f.get("vision"), f.get("max_context"), f.get("slots"),
             f.get("idle_unload_s"), f.get("source", ""), f.get("seen_at", 0.0),
             f.get("family")))
        self.db.commit()

    def close(self) -> None:
        self.db.close()


def _clean(field: str, v):
    """Type-coerce a detected value; None = not usable, skip it."""
    if field == "models":
        if isinstance(v, (list, tuple)):
            ids = [str(x) for x in v if isinstance(x, str) and x.strip()]
            return ids or None
        return None
    if field == "vision":
        return bool(v) if isinstance(v, bool) else None
    if field == "max_context":
        n = v if isinstance(v, int) and not isinstance(v, bool) else None
        return n if n and n > 0 else None
    if field == "slots":
        n = v if isinstance(v, int) and not isinstance(v, bool) else None
        return n if n and n >= 1 else None
    if field == "idle_unload_s":
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
            return float(v)
        return None
    if field == "family":
        s = v.strip() if isinstance(v, str) else ""
        return s if 0 < len(s) <= 64 else None
    return None


def _props_url(base_url: str) -> str:
    """llama.cpp's /props lives at the host root (same derivation as
    Backend.effective_health_url: strip a trailing /v1)."""
    base = base_url.rstrip("/")
    host = base[: -len("/v1")] if base.endswith("/v1") else base
    return host + PROPS_PATH


def parse_props(body: dict) -> dict:
    """VERIFIED llama.cpp b13595 /props shape -> detected facts.

    total_slots: parallel inference slots (top level).
    modalities.vision: whether the loaded model takes images.
    default_generation_settings.n_ctx: the PER-SLOT context window (with
    --parallel N, llama.cpp splits -c across slots; this is what one request
    actually gets - the right number for the router's context filter).
    Unknown/missing keys are simply not reported.
    """
    facts: dict = {}
    if not isinstance(body, dict):
        return facts
    ts = body.get("total_slots")
    if isinstance(ts, int) and not isinstance(ts, bool) and ts >= 1:
        facts["slots"] = ts
    mod = body.get("modalities")
    if isinstance(mod, dict) and isinstance(mod.get("vision"), bool):
        facts["vision"] = mod["vision"]
    dgs = body.get("default_generation_settings")
    if isinstance(dgs, dict):
        n_ctx = dgs.get("n_ctx")
        if isinstance(n_ctx, (int, float)) and not isinstance(n_ctx, bool) and n_ctx > 0:
            facts["max_context"] = int(n_ctx)
    return facts


def parse_models(body: dict) -> dict:
    """OpenAI-standard /v1/models shape -> detected facts.

    data[].id: the model ids the engine serves (llama.cpp also fills the
    legacy "models" key with the same content - data wins, models is the
    fallback).
    data[].architecture.input_modalities: "image" in the list = vision.
    data[].meta.n_ctx (llama.cpp) or data[].context_length (generic):
    context window; with several models the max is stored (backend-level
    field; an oversized request still fails safely upstream).
    """
    facts: dict = {}
    if not isinstance(body, dict):
        return facts
    data = body.get("data")
    if not isinstance(data, list):
        data = body.get("models")
    if not isinstance(data, list):
        return facts
    ids, ctxs = [], []
    vision = False
    saw_modality = False
    for m in data:
        if not isinstance(m, dict):
            continue
        mid = m.get("id") or m.get("name")
        if isinstance(mid, str) and mid.strip():
            ids.append(mid.strip())
        arch = m.get("architecture")
        if isinstance(arch, dict) and isinstance(arch.get("input_modalities"), list):
            saw_modality = True
            if "image" in arch["input_modalities"]:
                vision = True
        meta = m.get("meta")
        if isinstance(meta, dict):
            n_ctx = meta.get("n_ctx")
            if isinstance(n_ctx, (int, float)) and not isinstance(n_ctx, bool):
                ctxs.append(int(n_ctx))
        cl = m.get("context_length")
        if isinstance(cl, (int, float)) and not isinstance(cl, bool):
            ctxs.append(int(cl))
    if ids:
        facts["models"] = ids
    if saw_modality:
        facts["vision"] = vision
    ctxs = [c for c in ctxs if c > 0]
    if ctxs:
        facts["max_context"] = max(ctxs)
    return facts


FAMILY_FLIP_POLLS = 3


class FamilyWatch:
    """Confirmed engine-family per backend, with a flap guard (fleet audit
    2027-01-01, item 3).

    Pure state: the Discoverer feeds it one resolved family identity per
    poll (badge order minus the manual pin: the /health service string
    first, shape fingerprint as fallback - see _discover). It fires
    only when the SAME new family is seen on FAMILY_FLIP_POLLS consecutive
    polls. First detection establishes the family without firing (there is
    no old family to report and nothing stale to reset); an empty
    fingerprint clears the pending streak (a blip must never accumulate);
    a differing family restarts the streak. `forget` drops a backend
    entirely (purge sites), so a re-added id starts fresh.
    """

    def __init__(self) -> None:
        # backend id -> [confirmed, pending, streak]
        self._states: dict[str, list] = {}

    def observe(self, backend_id: str, family: str) -> str | None:
        """Feed one poll's fingerprint. Returns the previous confirmed
        family when a flip is CONFIRMED, else None."""
        st = self._states.setdefault(backend_id, ["", "", 0])
        if not family:
            st[1] = ""          # nothing reported: a blip clears pending
            st[2] = 0
            return None
        confirmed, pending, streak = st
        if not confirmed:
            st[0] = family      # first detection: never a "change"
            st[1] = ""
            st[2] = 0
            return None
        if family == confirmed:
            st[1] = ""
            st[2] = 0
            return None
        if family == pending:
            streak += 1
        else:
            pending, streak = family, 1
        st[1], st[2] = pending, streak
        if streak >= FAMILY_FLIP_POLLS:
            st[0] = pending
            st[1] = ""
            st[2] = 0
            return confirmed
        return None

    def confirmed(self, backend_id: str) -> str:
        """The currently confirmed family ("" = none/unknown)."""
        st = self._states.get(backend_id)
        return st[0] if st else ""

    def forget(self, backend_id: str) -> None:
        """Drop a backend (purged/removed): a re-added id starts fresh."""
        self._states.pop(backend_id, None)


class Discoverer:
    """Slow, non-waking metadata poller.

    Cadence: discover_interval_s (default 60 s) - these facts change when
    someone swaps a model or reconfigures an engine, not per second, and
    the health feed already covers the fast path for free. A backend that
    is offline, mid-load or disabled is skipped (nothing to learn, and a
    mid-load 503 must not look like a failure). Backends whose AUTO fields
    are ALL manual are skipped entirely: there is nothing to detect.
    """

    def __init__(self, states: dict, detected: Detected, *,
                 interval: float = 60.0, timeout: float = 2.0,
                 family_watch: FamilyWatch | None = None,
                 on_family_change=None):
        self.states = states
        self.detected = detected
        self.interval = interval
        self.timeout = timeout
        self.family_watch = family_watch if family_watch is not None \
            else FamilyWatch()
        self._on_family_change = on_family_change
        self.hits: dict[str, int] = {}     # backend id -> discovery requests made (tests)
        self._task: asyncio.Task | None = None
        self._client: httpx.AsyncClient | None = None
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()       # nudge: re-scan now (hot add/remove)

    def start(self) -> None:
        if self.interval <= 0:
            return                          # discovery disabled by settings
        # trust_env=False: same LAN-direct discipline as the prober
        self._client = httpx.AsyncClient(timeout=self.timeout, trust_env=False)
        self._task = asyncio.create_task(self._loop())

    def wake(self) -> None:
        self._wake.set()

    async def reconfigure(self, *, interval: float | None = None,
                          timeout: float | None = None) -> None:
        """Apply new values from a config reload (0.8.0), including starting
        or stopping the task when the interval crosses zero. start() bails
        out when interval <= 0 and stop() leaves _stop set, so a restart has
        to clear the event first."""
        if timeout is not None:
            self.timeout = timeout
            if self._client is not None:
                self._client.timeout = httpx.Timeout(timeout)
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
        else:
            self.wake()      # rescan now at the new cadence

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
            await self._cycle()
            if self._stop.is_set():
                break
            stop_t = asyncio.ensure_future(self._stop.wait())
            wake_t = asyncio.ensure_future(self._wake.wait())
            try:
                await asyncio.wait({stop_t, wake_t}, timeout=self.interval)
            finally:
                for t in (stop_t, wake_t):
                    if not t.done():
                        t.cancel()

    async def _cycle(self) -> None:
        targets = []
        for st in self.states.values():
            b = st.backend
            if not b.enabled or st.state in (State.OFFLINE, State.ONLINE_LOADING,
                                             State.DISABLED):
                continue
            if all(b.is_manual(f) for f in AUTO_FIELDS):
                continue        # everything pinned: nothing to detect
            targets.append(st)
        if not targets:
            return
        await asyncio.gather(*(self._discover(st) for st in targets),
                             return_exceptions=True)

    async def _discover(self, st) -> None:
        """One discovery pass for one backend. Every failure mode (offline,
        401/404, 503 mid-load, junk body) is a silent skip: discovery must
        never mark a backend down nor change its state."""
        b = st.backend
        assert self._client is not None
        self.hits[b.id] = self.hits.get(b.id, 0) + 1
        # Keyed engines answer 401 on /props and /v1/models without the key
        # (verified on the live fleet 2026-12; /health stays open) - send the
        # backend's own key exactly like forwarded traffic does. It only ever
        # goes to the engine's own host, and httpx does not follow redirects,
        # so a hostile redirect cannot leak it elsewhere.
        headers = {}
        key = b.resolved_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        facts: dict = {}
        source = ""
        props_body = None
        models_body = None
        # /props first: llama.cpp's values are the verified ones and win
        # where both endpoints report the same fact.
        try:
            r = await self._client.get(_props_url(b.base_url), headers=headers)
            if r.status_code == 200:
                props_body = r.json()
                f = parse_props(props_body)
                facts.update(f)
                if f:
                    source = "props"
        except (httpx.HTTPError, ValueError):
            pass
        try:
            r = await self._client.get(b.base_url.rstrip("/") + MODELS_PATH,
                                       headers=headers)
            if r.status_code == 200:
                models_body = r.json()
                f = parse_models(models_body)
                for k, v in f.items():
                    facts.setdefault(k, v)
                if f:
                    source = (source + "+" if source else "") + "v1/models"
        except (httpx.HTTPError, ValueError):
            pass
        # family fingerprint (0.7.0): zero extra HTTP - it reads the very
        # bodies already fetched above. Display-only fact. This claims the
        # llama.cpp FAMILY shape (derivatives serve it too), so at display
        # time the manual `engine` pin and the engine's self-reported
        # /health service both outrank it (wp/server.py _backend_dict).
        fam = fingerprint(props=props_body, models=models_body)
        if fam:
            facts["family"] = fam
            if not source:
                source = "fingerprint"
        if facts:
            self.detected.update(b.id, facts, source=source)
        # family-change watch (fleet audit 2027-01-01): fed EVERY poll -
        # an empty identity clears the pending streak, so a blip can
        # never accumulate toward a flip. The store update above already
        # happened, so a raising callback cannot corrupt it; discovery
        # must never break, hence the guard.
        #
        # Watch identity resolves in badge order MINUS the manual pin
        # (audit follow-up): the engine's self-reported /health service
        # string outranks the shape fingerprint, so the headline in-place
        # swap (strata -> basalt, both serving the same llama.cpp shapes
        # and so the same fingerprint) is visible here and the stale
        # prices reset. The pin stays display-only - editing it must
        # never wipe learned stats - and the store above keeps the pure
        # shape fingerprint (the dashboard badge already prefers the
        # service). Known blind spot: _note_health never clears a
        # previously-set service, so an engine that reports none keeps
        # the stale value and the watch stays blind to that swap.
        svc = (st.observed or {}).get("service", "")
        watch_fam = family_from_service(svc) or fam
        old = self.family_watch.observe(b.id, watch_fam)
        if old is not None and self._on_family_change is not None:
            try:
                self._on_family_change(b.id, old, watch_fam)
            except Exception as e:  # noqa: BLE001 - discovery must survive
                log.warning("on_family_change failed for %s: %s", b.id, e)