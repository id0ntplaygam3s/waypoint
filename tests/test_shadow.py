"""Shadow strategies (wp/shadow.py + the router hook, 0.8.15).

Two layers: the pure policy functions and tracker (arithmetic only), then
the router integration - decision rows carry the comparison, the pass is
off when the list is empty or holds no known name, and - the contract that
matters - shadow state NEVER changes what the live router dispatches to.
"""
from conftest import mk_job, mk_state
from wp.backends import State
from wp.config import Config, Settings
from wp.router import Router
from wp.shadow import ShadowTracker, pick_fixed_priority, pick_round_robin
from wp.stats import Learner


def _loaded(st):
    st.state = State.ONLINE_LOADED
    return st


def mk_router_cfg(states, tmp_path, **settings_kw):
    """mk_router with control over Settings (the conftest helper pins
    defaults); states keep their dict order = config order."""
    cfg = Config(settings=Settings(**settings_kw),
                 backends=[st.backend for st in states.values()])
    learner = Learner(str(tmp_path / "stats.db"))
    return Router(cfg, states, learner)


# ---------- pure policy functions ----------

def test_round_robin_rotates():
    cands = ["a", "b", "c"]
    assert [pick_round_robin(cands, i) for i in range(5)] == \
        ["a", "b", "c", "a", "b"]


def test_fixed_priority_walks_order():
    q = {"a": 5, "b": 9, "c": 1}
    assert pick_fixed_priority(["a", "b", "c"], ["b", "c"], q.get) == "b"
    # order names a backend that cannot serve: skipped, next wins
    assert pick_fixed_priority(["a", "c"], ["b", "c"], q.get) == "c"


def test_fixed_priority_quality_fallback():
    q = {"a": 5, "b": 9, "c": 1}
    # empty order -> highest quality
    assert pick_fixed_priority(["a", "b", "c"], [], q.get) == "b"
    # order names none of the candidates -> same fallback (a: 5 > c: 1)
    assert pick_fixed_priority(["a", "c"], ["b"], q.get) == "a"
    # tie -> FIRST in candidate (config) order, deterministically
    assert pick_fixed_priority(["a", "b"], [], lambda bid: 7) == "a"


# ---------- ShadowTracker ----------

def test_tracker_compare_counts_and_flags():
    t = ShadowTracker()
    q = {"a": 5, "b": 9}
    out = t.compare(["a", "b"], "a", ["round_robin", "fixed_priority"],
                    [], q.get)
    # rr: ptr 0 -> "a" (agrees); fp: empty order -> highest quality "b"
    assert out == {"round_robin": {"pick": "a", "agree": True},
                   "fixed_priority": {"pick": "b", "agree": False}}
    s = t.summary(["round_robin", "fixed_priority"])
    assert s["enabled"] == ["round_robin", "fixed_priority"]
    assert s["policies"]["round_robin"]["agreed"] == 1
    assert s["policies"]["fixed_priority"]["agreed"] == 0
    assert s["policies"]["round_robin"]["agree_pct"] == 100.0
    assert s["policies"]["fixed_priority"]["picks"] == {"b": 1}


def test_tracker_rotation_advances_per_decision():
    t = ShadowTracker()
    q = {"a": 1, "b": 1}
    first = t.compare(["a", "b"], "a", ["round_robin"], [], q.get)
    second = t.compare(["a", "b"], "b", ["round_robin"], [], q.get)
    assert first["round_robin"]["pick"] == "a"
    assert second["round_robin"]["pick"] == "b"     # ptr moved on


def test_tracker_off_and_unknown_never_touch_state():
    t = ShadowTracker()
    q = {"a": 1, "b": 1}
    # empty list: pass off
    assert t.compare(["a", "b"], "a", [], [], q.get) == {}
    # only unknown names: stored-but-inert, nothing compared
    assert t.compare(["a", "b"], "a", ["chaos"], [], q.get) == {}
    # nothing to choose from (no candidates): off regardless
    assert t.compare([], "a", ["round_robin"], [], q.get) == {}
    assert t._ptr == 0 and t._stats == {}


def test_tracker_unknown_mixed_with_known():
    t = ShadowTracker()
    q = {"a": 1, "b": 1}
    out = t.compare(["a", "b"], "a", ["chaos", "round_robin"], [], q.get)
    assert set(out) == {"round_robin"}             # chaos never compared
    s = t.summary(["chaos", "round_robin"])
    assert s["enabled"] == ["round_robin"]
    assert s["unsupported"] == ["chaos"]


def test_tracker_summary_zero_comparisons():
    t = ShadowTracker()
    s = t.summary(["round_robin"])
    rr = s["policies"]["round_robin"]
    assert rr["compared"] == 0 and rr["agreed"] == 0
    assert rr["agree_pct"] is None                 # no data, not zero percent
    assert rr["picks"] == {}


# ---------- router integration ----------

async def test_decision_rows_carry_shadow(tmp_path):
    """With the comparison opted into (off by default - a debugging aid),
    every dispatch row carries each policy's pick + agreement flag, keyed
    by the decision's candidate set."""
    states = {"a": _loaded(mk_state("a", slots=10, seed_decode_tps=100)),
              "b": _loaded(mk_state("b", slots=10, seed_decode_tps=100))}
    r = mk_router_cfg(states, tmp_path,
                      shadow_strategies=["round_robin", "fixed_priority"])
    await r.submit(mk_job("j1", out=10))
    row = r.decisions[-1]
    sh = row["shadow"]
    assert set(sh) == {"round_robin", "fixed_priority"}
    cands = list(row["alternatives"])
    assert cands == ["a", "b"]                     # config order
    # rr: first comparison starts at ptr 0; fp: empty best_order -> quality
    # fallback, both quality 0 -> first candidate
    assert sh["round_robin"]["pick"] == "a"
    assert sh["fixed_priority"]["pick"] == "a"
    assert sh["round_robin"]["agree"] == (row["backend"] == "a")


async def test_shadow_rotation_over_consecutive_dispatches(tmp_path):
    states = {"a": _loaded(mk_state("a", slots=10, seed_decode_tps=100)),
              "b": _loaded(mk_state("b", slots=10, seed_decode_tps=100))}
    r = mk_router_cfg(states, tmp_path, best_order=["b", "a"],
                      shadow_strategies=["round_robin", "fixed_priority"])
    await r.submit(mk_job("j1", out=10))
    await r.submit(mk_job("j2", out=10))
    rr1 = r.decisions[-2]["shadow"]["round_robin"]
    rr2 = r.decisions[-1]["shadow"]["round_robin"]
    assert rr1["pick"] == "a" and rr2["pick"] == "b"   # rotated
    # fixed_priority walks best_order: "b" every time, even when "a" wins
    fp1 = r.decisions[-2]["shadow"]["fixed_priority"]
    fp2 = r.decisions[-1]["shadow"]["fixed_priority"]
    assert fp1["pick"] == "b" and fp2["pick"] == "b"
    assert fp1["agree"] == (r.decisions[-2]["backend"] == "b")


async def test_empty_shadow_list_means_rows_carry_no_shadow(tmp_path):
    states = {"a": _loaded(mk_state("a", slots=1, seed_decode_tps=100))}
    r = mk_router_cfg(states, tmp_path, shadow_strategies=[])
    await r.submit(mk_job("j1", out=10))
    assert "shadow" not in r.decisions[-1]
    assert r.shadow_summary()["enabled"] == []


async def test_unknown_only_list_is_stored_but_inert(tmp_path):
    states = {"a": _loaded(mk_state("a", slots=1, seed_decode_tps=100))}
    r = mk_router_cfg(states, tmp_path, shadow_strategies=["chaos"])
    await r.submit(mk_job("j1", out=10))
    assert "shadow" not in r.decisions[-1]
    s = r.shadow_summary()
    assert s["enabled"] == [] and s["unsupported"] == ["chaos"]


async def test_shadow_never_changes_the_dispatch(tmp_path):
    """The contract: with the comparison on, the live router must pick
    exactly what it picks with the pass off - same fleet, same jobs."""
    def fleet():
        return {"a": _loaded(mk_state("a", slots=2, seed_decode_tps=100)),
                "b": _loaded(mk_state("b", slots=2, seed_decode_tps=60))}
    on = mk_router_cfg(fleet(), tmp_path,
                       best_order=["b", "a"],      # fp would divert to "b"
                       shadow_strategies=["round_robin", "fixed_priority"])
    off_dir = tmp_path / "off"
    off_dir.mkdir()
    off = mk_router_cfg(fleet(), off_dir, shadow_strategies=[])
    picks_on, picks_off = [], []
    for i in range(4):
        bid, _, _, _ = await on.submit(mk_job(f"on{i}", out=10))
        picks_on.append(bid)
    for i in range(4):
        bid, _, _, _ = await off.submit(mk_job(f"off{i}", out=10))
        picks_off.append(bid)
    assert picks_on == picks_off
    # and the comparison actually ran (not vacuously empty)
    assert on.decisions[0]["shadow"]["fixed_priority"]["pick"] == "b"


async def test_shed_and_no_capable_rows_carry_no_shadow(tmp_path):
    """A shed or a refusal made NO routing choice - there is nothing for a
    shadow policy to have picked differently."""
    states = {"a": _loaded(mk_state("a", slots=1, seed_decode_tps=100))}
    r = mk_router_cfg(states, tmp_path,
                      shadow_strategies=["round_robin", "fixed_priority"])
    await r._record_shed(mk_job("j1"), "queue-cap", "test shed", 5.0)
    await r.record_no_capable(mk_job("j2"), "no backend fits")
    assert len(r.decisions) == 2
    assert all("shadow" not in d for d in r.decisions)


async def test_shadow_summary_follows_hot_settings(tmp_path):
    """shadow_summary reads the CURRENT settings: a hot config edit that
    empties the list turns the summary off without a restart."""
    states = {"a": _loaded(mk_state("a", slots=10, seed_decode_tps=100))}
    r = mk_router_cfg(states, tmp_path,
                      shadow_strategies=["round_robin", "fixed_priority"])
    await r.submit(mk_job("j1", out=10))
    assert r.shadow_summary()["enabled"] == ["round_robin", "fixed_priority"]
    r.config.settings.shadow_strategies = []
    assert r.shadow_summary()["enabled"] == []