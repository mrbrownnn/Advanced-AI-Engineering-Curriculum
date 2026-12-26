"""Lab D experiment: rank three recovery policies by two kinds of score, under load.

    python experiments/run_load.py [--seeds 5]
"""
import argparse
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from loadsim import simulate  # noqa: E402
from scoring import (attribute_time, final_answer_score, outcome, rank_disagreement, ranking,  # noqa: E402
                     report)

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()

WINDOW_S, TOLERANCE = 300.0, 0.02
POLICIES = ("no_retry", "blind_retry", "verify_first")
SLICES = ("all", "healthy", "transient", "lost_write", "permanent", "wrong_content")
CONDITIONS = {"light": dict(rate_per_s=0.3, slots=16), "busy": dict(rate_per_s=0.5, slots=8),
              "overload": dict(rate_per_s=0.8, slots=8)}

rows, agg, flips = [], {}, []
for cond, kw in CONDITIONS.items():
    runs = {p: [e for s in range(args.seeds) for e in simulate(p, s, window_s=WINDOW_S, **kw)] for p in POLICIES}
    for p, eps in runs.items():
        rows += [{"condition": cond, "policy": p, "episode": i, "slice": e.slice, "size": e.size, "outcome": outcome(e),
                  "answer_correct": e.answer_correct, "effects": e.effects, "intended": e.intended_effects,
                  "elapsed_s": None if e.end_s is None else round(e.end_s - e.arrival_s, 3),
                  "cost_uusd": sum(s.cost_uusd for s in e.spans)} for i, e in enumerate(eps)]
    print(f"\n== {cond}: {kw}, {len(runs['no_retry'])} offered episodes per policy")
    agg[cond] = {}
    for sl in SLICES:
        pick = {p: [e for e in eps if sl in ("all", e.slice)] for p, eps in runs.items()}
        rep = {p: report(eps, WINDOW_S * args.seeds) for p, eps in pick.items()}
        final = {p: final_answer_score(eps) for p, eps in pick.items()}
        full = {p: r["success_fraction"] for p, r in rep.items()}
        ra, rb = ranking(final, True, TOLERANCE), ranking(full, True, TOLERANCE)
        changed = rank_disagreement(ra, rb)
        flips += [(cond, sl)] if changed else []
        agg[cond][sl] = {"final_answer": {p: round(v, 4) for p, v in final.items()}, "report": rep,
                         "rank_final_answer": ra, "rank_verified": rb, "pairs_changed": changed}
        print(f"  {sl:13} " + "  ".join(f"{p}: answer={final[p]:.2f} verified={full[p]:.2f}" for p in POLICIES)
              + f"  pairs changed={changed}")
    for p in POLICIES:
        r = agg[cond]["all"]["report"][p]
        p95 = "none" if r["p95_s"] is None else f"{r['p95_s']:.1f}"
        print(f"  {p:13} goodput={r['goodput_per_s']:.3f}/s cost/success={r['cost_per_success']:.0f} p95={p95} extra effects="
              f"{r['extra_effects']} handed over={r['interventions']} rejected={r['outcomes']['rejected']} "
              f"unfinished={r['outcomes']['unfinished']} recovered={r['recovered']}/{r['fault_opportunities']}")

    # BREAK: three ways to lose data, and what each does to the policy order.
    truth = {p: agg[cond]["all"]["report"][p] for p in POLICIES}
    ended = {p: [e for e in eps if e.terminal == "success"] for p, eps in runs.items()}
    done = {p: [e for e in eps if e.end_s is not None and e.spans] for p, eps in runs.items()}
    damaged = {
        "drop_unanswered (success fraction)": (
            {p: report(eps, 1.0)["success_fraction"] for p, eps in ended.items()},
            {p: truth[p]["success_fraction"] for p in POLICIES}, True, TOLERANCE),
        "drop_failed_attempts (cost per success)": (
            {p: sum(s.cost_uusd for e in eps for s in e.spans if s.ok) / truth[p]["outcomes"]["verified_success"]
             for p, eps in ended.items()},
            {p: truth[p]["cost_per_success"] for p in POLICIES}, False, 500.0),
        "sum_overlapping_spans (mean seconds)": (
            {p: sum(s.end_s - s.start_s for e in eps for s in e.spans) / len(eps) for p, eps in done.items()},
            {p: sum(sum(attribute_time(e).values()) for e in eps) / len(eps) for p, eps in done.items()}, False, 0.5)}
    agg[cond]["damage"] = {}
    for name, (wrong, right, up, tol) in damaged.items():
        n = rank_disagreement(ranking(wrong, up, tol), ranking(right, up, tol))
        agg[cond]["damage"][name] = {"wrong": wrong, "right": right, "pairs_changed": n}
        print(f"  BREAK {name}: " + " ".join(f"{p}={wrong[p]:.2f} (true {right[p]:.2f})" for p in POLICIES)
              + f"  pairs changed={n}")
print("\nranking changed in:", flips)

path = labkit.write_run(LAB, "load", rows, {
    "question": "Does full offered-episode accounting rank recovery policies differently from final-answer scoring?",
    "workload": {"configuration": CONDITIONS, "window_s": WINDOW_S, "seeds": args.seeds, "tie_tolerance": TOLERANCE},
    "aggregated_metrics": agg,
    "known_limitations": ["simulated load; fault mix and latencies are assumptions",
                          "spans are not written to raw.jsonl; simulate(policy, seed, ...) regenerates them",
                          "episodes in one window share queues and are not independent"],
})
print(f"wrote {len(rows)} rows to {path}")
