"""LAB D experiment: paired comparison under a shift, then a search for counterexamples.

Writes results/<stamp>-shift/{raw.jsonl,result.yaml}. Everything is synthetic.
    python experiments/run_shift.py
    LAB_IMPL=solution python experiments/run_shift.py
"""
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-c-cache-quality-debt")
from frontier import paired_difference, select, summarize  # noqa: E402
from policies import always_strong, calibrate_threshold, cascade, router  # noqa: E402
from tasks import Costs, Mix, make_tasks  # noqa: E402

FLOOR, CEILING_S, N = 0.80, 3.0, 4000
rows = []


def run(mix, costs, share=None):
    """share None: match the router's strong share to the cascade's base escalation."""
    base = make_tasks(N, replace(mix, hard_share=0.4))
    if share is None:
        share = summarize([cascade(t, costs) for t in base])["strong_share"]
    frozen = calibrate_threshold([t.score for t in base], share)
    out = {}
    for name, hard in (("base", 0.4), ("shift", 0.8)):
        tasks = make_tasks(N, replace(mix, hard_share=hard))
        fixed_share = calibrate_threshold([t.score for t in tasks], share)
        out[name] = {
            "strong": [always_strong(t, costs) for t in tasks],
            "router_fixed_share": [router(t, costs, fixed_share) for t in tasks],
            "router_fixed_threshold": [router(t, costs, frozen) for t in tasks],
            "cascade": [cascade(t, costs) for t in tasks],
        }
    return out


def deltas(out):
    d = {}
    for policy in ("router_fixed_share", "cascade"):
        a, b = summarize(out["base"][policy]), summarize(out["shift"][policy])
        d[policy] = {"abs": b["cps"] - a["cps"], "rel": b["cps"] / a["cps"] - 1,
                     "escalation_change": b["strong_share"] - a["strong_share"]}
    return d


main = run(Mix(), Costs())
for slice_name, policies in main.items():
    options = []
    for name, outcomes in policies.items():
        s = summarize(outcomes)
        rows.append({"part": "main", "slice": slice_name, "policy": name, **s})
        options.append({"name": name, "success_lcb": s["interval"][0], "p95_s": s["p95_s"], "cps": s["cps"]})
        print(f"{slice_name:5s} {name:22s} strong={s['strong_share']:.3f} success={s['success']:.3f} "
              f"lcb={s['interval'][0]:.3f} p95={s['p95_s']:.2f}s cps={s['cps']:.6f} "
              f"wrong_accepted={s['wrong_accepted']}")
    chosen = select(options, FLOOR, CEILING_S)
    diff = paired_difference(policies["cascade"], policies["router_fixed_share"])
    rows.append({"part": "gate", "slice": slice_name, **chosen, "cascade_minus_router": diff})
    print(f"      feasible={chosen['feasible']} rejected={chosen['rejected']}")
    print(f"      cascade - router success {diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]")
main_delta = deltas(main)
print("CPS rise under shift:", main_delta)

# Search for shifts where the cascade's CPS rises no more than the router's.
search = []
for f_hard in (0.0, 0.15, 0.30, 0.60):
    for strong_price in (0.0015, 0.003, 0.006, 0.024):
        for share in (0.1, 0.3, 0.6, 0.9):
            d = deltas(run(Mix(f_hard=f_hard), Costs(strong=strong_price), share))
            cell = {"part": "search", "f_hard": f_hard, "strong_usd": strong_price, "router_share": share,
                    "cascade_abs": d["cascade"]["abs"], "router_abs": d["router_fixed_share"]["abs"],
                    "cascade_rel": d["cascade"]["rel"], "router_rel": d["router_fixed_share"]["rel"]}
            rows.append(cell)
            search.append(cell)
n_abs = sum(c["cascade_abs"] <= c["router_abs"] for c in search)
n_rel = sum(c["cascade_rel"] <= c["router_rel"] for c in search)
print(f"counterexample cells out of {len(search)}: absolute rise {n_abs}, relative rise {n_rel}")

for load in (0.0, 0.3, 0.6):
    tasks = make_tasks(N, Mix(load=load))
    s = summarize([cascade(t, Costs()) for t in tasks])
    r = summarize([always_strong(t, Costs()) for t in tasks])
    rows.append({"part": "load", "load": load, "cascade_p95_s": s["p95_s"], "strong_p95_s": r["p95_s"]})
    print(f"load {load}: P95 cascade {s['p95_s']:.2f}s, always-strong {r['p95_s']:.2f}s")

path = labkit.write_run(LAB, "shift", rows, {
    "question": "Does a weak-model-hard shift raise cascade cost per success more than a fixed-share router's?",
    "workload": {"configuration": "synthetic paired tasks, seed 22, n=4000, hard share 0.4 -> 0.8"},
    "aggregated_metrics": {"cps_rise": main_delta, "search_cells": len(search),
                           "counterexamples_absolute": n_abs, "counterexamples_relative": n_rel},
    "known_limitations": ["synthetic task outcomes, router scores, costs and latencies",
                          "load is a latency stretch factor, not a queue model"],
})
print(f"wrote {len(rows)} rows to {path}")
