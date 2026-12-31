"""Shadow strategies (0.8.15): the comparison pass the config list promised.

`shadow_strategies` names naive policies Waypoint evaluates alongside every
real dispatch decision: what each policy WOULD have chosen, from the same
candidate set the live router scored (the decision's `alternatives` map).
The outcome rides the decision row and rolls up for the dashboard - purely
observational. Shadow picks never route traffic, never mutate routing
state, and an empty list turns the pass off entirely (rows then carry no
shadow field at all).

Policy semantics (kept honest in docs/concepts.md s8 + the glossary):

- round_robin - rotates over the candidates in config order, ignoring load,
  slots and stickiness: what a plain load balancer would do. The pointer is
  shadow-only state and advances once per compared decision.
- fixed_priority - takes the first candidate in the configured priority
  order (`best_order`); when that order is empty or names none of the
  candidates it falls back to the highest `quality` (ties keep candidate
  order) - the same rule the "best" alias uses (proxy.pick_alias_backend).

Candidates are the decision-time capable set (capability filter passed, not
offline, not thermal-held, not avoided by this request). Slot fullness is
NOT filtered out: naive policies ignore load, and that divergence is
exactly what the comparison is for. Names outside SHADOW_STRATEGIES are
stored and round-tripped (validation is format-level) but never compared.
"""
from __future__ import annotations

from .config import SHADOW_STRATEGIES


def pick_round_robin(cands: list[str], ptr: int) -> str:
    """The candidate at the rotation pointer (the caller advances it)."""
    return cands[ptr % len(cands)]


def pick_fixed_priority(cands: list[str], order: list[str], quality_of) -> str:
    """First candidate in the priority order; highest quality when the
    order is empty or names none of them. max() keeps the FIRST of ties and
    cands is in config order, so equal quality resolves deterministically."""
    known = set(cands)
    for bid in order:
        if bid in known:
            return bid
    return max(cands, key=quality_of)


class ShadowTracker:
    """Rotation state + rolling comparison stats. Runtime-only, like the
    decisions ring: a restart starts the window empty."""

    def __init__(self) -> None:
        self._ptr = 0
        self._stats: dict[str, dict] = {}

    def _policy_stats(self, policy: str) -> dict:
        st = self._stats.get(policy)
        if st is None:
            st = {"compared": 0, "agreed": 0, "picks": {}}
            self._stats[policy] = st
        return st

    def compare(self, cands: list[str], live: str, policies: list[str],
                order: list[str], quality_of) -> dict:
        """What each enabled known policy would have picked, and whether it
        agrees with the backend the live router actually chose.

        Returns {} - the row then carries no shadow field - when the pass is
        off (no known policy enabled) or there is nothing to choose from.
        The rotation pointer advances only for compared round-robin
        decisions, so toggling the list never disturbs the live router."""
        known = [p for p in policies if p in SHADOW_STRATEGIES]
        if not known or not cands:
            return {}
        out: dict = {}
        for policy in known:
            if policy == "round_robin":
                pick = pick_round_robin(cands, self._ptr)
                self._ptr += 1
            else:
                pick = pick_fixed_priority(cands, order, quality_of)
            st = self._policy_stats(policy)
            st["compared"] += 1
            agree = pick == live
            if agree:
                st["agreed"] += 1
            st["picks"][pick] = st["picks"].get(pick, 0) + 1
            out[policy] = {"pick": pick, "agree": agree}
        return out

    def summary(self, policies: list[str]) -> dict:
        """The public rollup (/_view): which policies are compared, which
        stored names are not, and per-policy counts since start."""
        known = [p for p in policies if p in SHADOW_STRATEGIES]
        unsupported = [p for p in policies if p not in SHADOW_STRATEGIES]
        out: dict = {}
        for policy in known:
            st = self._stats.get(policy) or {"compared": 0, "agreed": 0,
                                             "picks": {}}
            compared = st["compared"]
            out[policy] = {
                "compared": compared,
                "agreed": st["agreed"],
                "agree_pct": (round(100.0 * st["agreed"] / compared, 1)
                              if compared else None),
                "picks": dict(st["picks"]),
            }
        return {"enabled": known, "unsupported": unsupported,
                "policies": out}
