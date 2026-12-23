"""Old-vs-new ETA calibration comparison (0.5.0 evidence harness).

Answers one question with deterministic evidence: does the 0.5.0 ETA
re-pricing (workstreams A/B/C) land closer to reality than the 0.4.x
pricing it replaces, on representative workloads?

Design
------
- VERSION-ADAPTIVE: this script runs against WHATEVER ``wp`` package is
  importable from its own tree. Run it from the 0.4.x worktree and it
  exercises the REAL old Router/Learner/predict_output_len; run it from
  the 0.5.0 tree and it exercises the REAL new ones. The only
  version-dependent branch is the per-backend length source
  (``gen_len_estimate`` on 0.5.0 vs ``gen_tokens_mean`` on 0.4.x), which
  is exactly the prediction rule each version's proxy uses. Everything
  else - the ETA formula, the cache credit, the prefill floor, the length
  aggregation - is each version's OWN shipped code path, not a
  reimplementation.
- DETERMINISTIC + SEEDED: traffic, cache reuse and the outlier tail all
  come from ``random.Random(seed)``. No wall-clock, no live backend, no
  asyncio timing in the priced path - the router is scored with the pure
  ``_backend_eta`` arithmetic against a warm, idle single backend, so
  load_wait/queue_wait are 0 and the comparison isolates ETA PRICING
  accuracy from routing quality (bench_router.py covers routing).
- GROUND TRUTH is simulated at known true engine rates on the UNCACHED
  prompt remainder (what the engine's prefix cache actually leaves to
  process) plus a fixed scheduling/wake overhead - the very overhead that
  makes tiny prefill samples biased, and the reason the live fleet
  over-priced.

Scope / honesty notes
---------------------
- Single warm idle backend per run: measures the PRICING formula, not
  routing or contention. Cold-load and queue accounting are covered by
  the routing-safety regressions and bench_router.py.
- Seeds are set to the true rates for BOTH versions (the bench_router
  convention: "what a well-configured admin would set"), so the measured
  delta is purely each version's LEARNING behaviour - the prefill sample
  floor, the cache-evidence credit, and the robust length window.
- A ratio is eta_priced / actual. >1 = conservative (over-priced),
  <1 = optimistic (under-priced). The target is a MEDIAN ratio <= 1.5x;
  this script reports it and makes no claim beyond the data it prints.

Usage:  python scripts/eta_calibration_compare.py            # both sides
        python scripts/eta_calibration_compare.py --side old
Run from each tree; merge with --merge to build the comparison table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from wp.backends import BackendState, State          # noqa: E402
from wp.config import Backend, Config, Settings     # noqa: E402
from wp.proxy import predict_output_len             # noqa: E402
from wp.router import Job, Router                   # noqa: E402
from wp.stats import Learner                        # noqa: E402

# ---------------------------------------------------------------------------
# simulated hardware (REAL tok/s / seconds; no time compression here - the
# priced path is pure arithmetic, so there is nothing to compress)
# ---------------------------------------------------------------------------

PREFILL_TPS_TRUE = 900.0     # engine prompt-processing rate
DECODE_TPS_TRUE = 80.0       # engine generation rate
PREFILL_OVERHEAD_S = 0.18    # fixed scheduling/wake residue per request: the
                             # overhead that dominates TINY prefills and biases
                             # the learned prefill rate downward (workstream C's
                             # target). Large prefills amortise it.
OUTPUT_LEN_DEFAULT = 400     # settings.output_len_default


# ---------------------------------------------------------------------------
# representative workloads (seeded, deterministic)
# ---------------------------------------------------------------------------
# Each workload is a dict describing how to draw (prompt_tokens, cached,
# out_tokens, sticky) for n jobs. The shapes mirror the live fleet:
#   chat       - short replies, modest prompts, no prefix reuse
#   reasoning  - large prompts with heavy prefix reuse on session repeats,
#                outputs centred ~770 with a 2300+ outlier tail (the exact
#                distribution that contaminated the 0.4.x EWMA)
#   mixed      - a blend of the two

def _gen_workload(name: str, rng: random.Random, n: int) -> list[dict]:
    jobs = []
    for i in range(n):
        if name == "chat":
            prompt = rng.randint(200, 800)
            cached = None                       # no prefix reuse reported
            sticky = False
            if rng.random() < 0.8:
                out = rng.randint(32, 128)
            else:
                out = rng.randint(200, 500)
        elif name == "reasoning":
            prompt = rng.randint(1500, 3500)
            # uncached remainder: 80% tiny (40-120, above the OLD 32 floor but
            # below the NEW 128 floor - the biased region where wake overhead
            # dominates), 20% honest (150-400). The live engine prefix cache
            # "served almost everything", so tiny remainders dominate.
            if rng.random() < 0.80:
                work = rng.randint(40, 120)
            else:
                work = rng.randint(150, 400)
            work = min(work, prompt)
            cached = prompt - work              # engine reports the hit
            sticky = True                       # session repeat on the box
            # output: ~770 median with a 2300+ outlier tail
            r = rng.random()
            if r < 0.70:
                out = rng.randint(600, 900)
            elif r < 0.95:
                out = rng.randint(1200, 1800)
            else:
                out = rng.randint(2300, 2700)
        elif name == "mixed":
            if rng.random() < 0.5:
                prompt = rng.randint(200, 800)
                cached = None
                sticky = False
                out = rng.randint(32, 200) if rng.random() < 0.8 else rng.randint(300, 600)
            else:
                prompt = rng.randint(1500, 3500)
                work = rng.randint(40, 120) if rng.random() < 0.80 else rng.randint(150, 400)
                work = min(work, prompt)
                cached = prompt - work
                sticky = True
                r = rng.random()
                out = (rng.randint(600, 900) if r < 0.7
                       else rng.randint(1200, 1800) if r < 0.95
                       else rng.randint(2300, 2700))
        else:
            raise SystemExit(f"unknown workload {name}")
        jobs.append({"prompt": prompt, "cached": cached, "out": out,
                     "sticky": sticky})
    return jobs


WORKLOADS = ["chat", "reasoning", "mixed"]


# ---------------------------------------------------------------------------
# the run: sequential replay against a warm idle backend
# ---------------------------------------------------------------------------

def _length_preds(learner, bid: str) -> float:
    """Per-backend TOTAL-length prediction, exactly as each version's proxy
    feeds predict_output_len: 0.5.0 exposes gen_len_estimate (robust window
    median); 0.4.x only has the gen_tokens_mean EWMA."""
    if hasattr(learner, "gen_len_estimate"):
        return learner.gen_len_estimate(bid, fallback=OUTPUT_LEN_DEFAULT)
    return learner.get(bid).gen_tokens_mean


def run_side(seed: int, n_per_workload: int) -> dict:
    """Drive the importable wp package over the workloads; return per-job
    (priced eta, ground-truth actual) for each workload."""
    out: dict[str, list] = {}
    for wl in WORKLOADS:
        # Stable per-workload seed: Python's hash() on str is salted per
        # process (PYTHONHASHSEED), so it would make the workload differ
        # run-to-run. A content digest is reproducible across processes.
        wl_seed = int(hashlib.sha256(wl.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed + wl_seed % 10000)
        jobs = _gen_workload(wl, rng, n_per_workload)

        backend = Backend(id="b1", name="b1", base_url="http://b1.invalid/v1",
                          slots=1,
                          seed_decode_tps=DECODE_TPS_TRUE,
                          seed_prefill_tps=PREFILL_TPS_TRUE,
                          seed_cold_load_s=0.0)
        st = BackendState(backend)
        st.state = State.ONLINE_LOADED          # warm: no cold-load charge
        cfg = Config(settings=Settings(default_model="m",
                                       output_len_default=OUTPUT_LEN_DEFAULT),
                     backends=[backend])
        learner = Learner(":memory:")
        router = Router(cfg, {"b1": st}, learner)

        rows = []
        for idx, j in enumerate(jobs):
            prompt, cached, out_tok, sticky = (j["prompt"], j["cached"],
                                               j["out"], j["sticky"])
            # --- price the job the way THIS version's proxy would ---
            preds = [_length_preds(learner, "b1")]
            body = {}                            # no max_tokens cap: isolate
            out_pred = predict_output_len(preds, body, OUTPUT_LEN_DEFAULT)
            job = Job(rid=f"w{idx}", input_tokens=float(prompt),
                      output_pred=float(out_pred), model="m")
            if sticky:
                job.session_key = f"s{idx}"
                job.sticky_preferred = "b1"
            br = router._backend_eta(st, job)
            eta = br.total

            # --- ground truth at the true rates on the uncached remainder ---
            work = prompt if cached is None else max(prompt - cached, 0)
            actual_prefill = work / PREFILL_TPS_TRUE + PREFILL_OVERHEAD_S
            actual_decode = out_tok / DECODE_TPS_TRUE
            actual = actual_prefill + actual_decode

            rows.append({"idx": idx, "eta": round(eta, 4),
                         "actual": round(actual, 4),
                         "ratio": round(eta / actual, 4) if actual > 0 else None,
                         "out_pred": round(out_pred, 1), "out_true": out_tok,
                         "prompt": prompt, "cached": cached,
                         "prefill": round(br.prefill, 3),
                         "decode": round(br.decode, 3),
                         "cache_discount": round(br.cache_discount, 3)})

            # --- feed the completion back, as the proxy does on completion ---
            learner.record_request(
                "b1", prompt, out_tok,
                prefill_s=actual_prefill, decode_s=actual_decode,
                cold_load_s=None,
                seed_decode_tps=DECODE_TPS_TRUE,
                seed_prefill_tps=PREFILL_TPS_TRUE,
                cached_tokens=cached)
        learner.close()
        out[wl] = rows
    return out


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _stats(ratios: list[float]) -> dict:
    if not ratios:
        return {}
    s = sorted(ratios)
    n = len(s)
    return {
        "n": n,
        "median_ratio": round(statistics.median(s), 3),
        "mean_ratio": round(statistics.mean(s), 3),
        "p90_ratio": round(s[min(n - 1, int(0.90 * n))], 3),
        "frac_conservative": round(sum(1 for r in s if r > 1.05) / n, 3),
        "frac_optimistic": round(sum(1 for r in s if r < 0.95) / n, 3),
        "frac_accurate": round(sum(1 for r in s if 0.95 <= r <= 1.05) / n, 3),
    }


def render_markdown(old: dict | None, new: dict | None, side: str) -> str:
    lines = ["# ETA calibration: old vs new (0.5.0)", ""]
    lines.append(f"- side run: **{side}** | true rates: prefill "
                 f"{PREFILL_TPS_TRUE:.0f} tok/s, decode {DECODE_TPS_TRUE:.0f} "
                 f"tok/s, overhead {PREFILL_OVERHEAD_S:.2f}s")
    lines.append("- ratio = eta_priced / actual (>1 conservative, <1 optimistic)")
    lines.append("")
    data = new or old
    label = "new (0.5.0)" if new else "old (0.4.x)"
    lines.append(f"## {label}")
    lines.append("")
    lines.append("| workload | n | median ratio | mean ratio | p90 ratio "
                 "| % conservative | % optimistic | % accurate |")
    lines.append("|---|---|---|---|---|---|---|---|")
    all_ratios = []
    for wl in WORKLOADS:
        rows = data.get(wl, [])
        ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
        all_ratios.extend(ratios)
        s = _stats(ratios)
        lines.append(f"| {wl} | {s.get('n', 0)} | {s.get('median_ratio', '-')} "
                     f"| {s.get('mean_ratio', '-')} | {s.get('p90_ratio', '-')} "
                     f"| {100 * s.get('frac_conservative', 0):.0f}% "
                     f"| {100 * s.get('frac_optimistic', 0):.0f}% "
                     f"| {100 * s.get('frac_accurate', 0):.0f}% |")
    lines.append("")
    overall = _stats(all_ratios)
    lines.append(f"Overall median ratio (all workloads): "
                 f"**{overall.get('median_ratio', '-')}** "
                 f"(target <= 1.5x)")
    lines.append("")
    return "\n".join(lines)


def _verdict(median_ratio: float) -> str:
    if median_ratio > 1.05:
        return "conservative (over-priced)"
    if median_ratio < 0.95:
        return "optimistic (under-priced)"
    return "accurate"


def render_merged(old_blob: dict, new_blob: dict) -> str:
    """Side-by-side old-vs-new comparison from two saved runs (same seed =>
    identical job shapes). This is the table the 0.5.0 report embeds."""
    old, new = old_blob["data"], new_blob["data"]
    lines = ["# ETA calibration: old (0.4.x) vs new (0.5.0)", ""]
    lines.append(f"- seed {old_blob['seed']} | {old_blob['jobs']} jobs/workload "
                 f"| true rates: prefill {PREFILL_TPS_TRUE:.0f} tok/s, decode "
                 f"{DECODE_TPS_TRUE:.0f} tok/s, wake overhead {PREFILL_OVERHEAD_S:.2f}s")
    lines.append("- ratio = eta_priced / simulated ground truth "
                 "(>1.05 conservative, <0.95 optimistic, else accurate)")
    lines.append("")
    lines.append("## Per-workload calibration (median ratio)")
    lines.append("")
    lines.append("| workload | old median | new median | old verdict | new verdict "
                 "| old p90 | new p90 |")
    lines.append("|---|---|---|---|---|---|---|")
    all_old, all_new = [], []
    for wl in WORKLOADS:
        orows, nrows = old.get(wl, []), new.get(wl, [])
        oR = [r["ratio"] for r in orows if r["ratio"] is not None]
        nR = [r["ratio"] for r in nrows if r["ratio"] is not None]
        all_old.extend(oR); all_new.extend(nR)
        os_, ns_ = _stats(oR), _stats(nR)
        lines.append(f"| {wl} | {os_.get('median_ratio','-')} | {ns_.get('median_ratio','-')} "
                     f"| {_verdict(os_.get('median_ratio', 1.0))} "
                     f"| {_verdict(ns_.get('median_ratio', 1.0))} "
                     f"| {os_.get('p90_ratio','-')} | {ns_.get('p90_ratio','-')} |")
    lines.append("")
    oAll, nAll = _stats(all_old), _stats(all_new)
    lines.append(f"**Overall median ratio: old {oAll.get('median_ratio','-')}x  ->  "
                 f"new {nAll.get('median_ratio','-')}x**  (target <= 1.5x)")
    lines.append("")
    lines.append(f"Overall spread: old p90 {oAll.get('p90_ratio','-')}x / "
                 f"{100*oAll.get('frac_conservative',0):.0f}% conservative; "
                 f"new p90 {nAll.get('p90_ratio','-')}x / "
                 f"{100*nAll.get('frac_conservative',0):.0f}% conservative.")
    lines.append("")
    return "\n".join(lines)


def render_examples(old_blob: dict, new_blob: dict, per_workload: int = 3) -> str:
    """A few representative per-job rows: old ETA, new ETA, ground truth,
    ratio, verdict - the row-level evidence behind the aggregates."""
    old, new = old_blob["data"], new_blob["data"]
    lines = ["## Representative per-job rows", ""]
    lines.append("| workload | idx | prompt | cached | out_true | out_pred old/new "
                 "| ETA old | ETA new | actual | ratio old | ratio new | verdict old/new |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for wl in WORKLOADS:
        orows, nrows = old.get(wl, []), new.get(wl, [])
        # pick rows spread across the old-side ratio distribution
        ranked = sorted(range(len(orows)), key=lambda i: orows[i]["ratio"] or 0)
        picks = [ranked[len(ranked)//4], ranked[len(ranked)//2], ranked[3*len(ranked)//4]]
        for i in sorted(set(picks)):
            o, n = orows[i], nrows[i]
            lines.append(
                f"| {wl} | {o['idx']} | {o['prompt']} | "
                f"{o['cached'] if o['cached'] is not None else '-'} | {o['out_true']} "
                f"| {o['out_pred']:.0f}/{n['out_pred']:.0f} "
                f"| {o['eta']:.1f}s | {n['eta']:.1f}s | {o['actual']:.1f}s "
                f"| {o['ratio']:.2f} | {n['ratio']:.2f} "
                f"| {_verdict(o['ratio'])} / {_verdict(n['ratio'])} |")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--side", default="new", choices=["old", "new"],
                    help="label for this run (informational)")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--jobs", type=int, default=120,
                    help="jobs per workload")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--md-out", default="")
    ap.add_argument("--merge", nargs=2, metavar=("OLD_JSON", "NEW_JSON"),
                    help="instead of running, merge two saved runs into the "
                         "old-vs-new comparison table")
    args = ap.parse_args()

    if args.merge:
        with open(args.merge[0], encoding="utf-8") as f:
            old_blob = json.load(f)
        with open(args.merge[1], encoding="utf-8") as f:
            new_blob = json.load(f)
        md = render_merged(old_blob, new_blob) + "\n" + \
            render_examples(old_blob, new_blob)
        print(md)
        if args.md_out:
            os.makedirs(os.path.dirname(args.md_out) or ".", exist_ok=True)
            with open(args.md_out, "w", encoding="utf-8") as f:
                f.write(md)
            print(f"wrote {args.md_out}")
        return

    data = run_side(args.seed, args.jobs)
    # render against whichever side we actually ran
    md = render_markdown(data if args.side == "old" else None,
                         data if args.side == "new" else None, args.side)
    print(md)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"side": args.side, "seed": args.seed,
                       "jobs": args.jobs, "data": data}, f, indent=1)
        print(f"wrote {args.json_out}")
    if args.md_out:
        os.makedirs(os.path.dirname(args.md_out) or ".", exist_ok=True)
        with open(args.md_out, "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print(f"wrote {args.md_out}")


if __name__ == "__main__":
    main()
