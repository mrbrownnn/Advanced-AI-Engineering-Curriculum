"""Lab D experiment: matched RAG / long-context / hybrid / cached-prefix comparison.

Simulation only: see the assumptions at the top of fixtures/service.py.
    python experiments/run_routes.py
"""
import math
import pathlib
import sys
from dataclasses import asdict

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from decision import Constraints, choose, select_route, tie_lambda_c, utility  # noqa: E402
from measure import check_matched, paired_difference, slo_goodput, summarize  # noqa: E402
from service import ROUTES, SLICES, Assumptions, arrivals, make_questions, run_route  # noqa: E402

THRESHOLD, MAX_LC, L_L, L_C, SEED = 0.55, 100_000, 0.02, 5.0, 31
LIMITS = Constraints()
LOADS = {"calm 2/s": (2.0, 1.0), "busy 5/s": (5.0, 1.0), "bursty 5/s": (5.0, 4.0)}


def router(threshold=THRESHOLD):
    return lambda q: choose(q.signal, q.corpus_tokens, threshold, MAX_LC)


def run_all(questions, times, a=Assumptions(), threshold=THRESHOLD, routes=ROUTES):
    runs = {r: run_route(r, questions, times, a, router(threshold)) for r in routes}
    check_matched({r: {"snapshot": "S", "eligible": tuple(q.corpus_tokens for q in questions), "reader": a,
                       "questions": tuple(x.qid for x in runs[r]), "arrivals": tuple(times)} for r in routes})
    return runs


def show(name, d):
    print(f"  {name}: selected {d.selected};",
          "utility", {k: round(v, 3) for k, v in d.utilities.items()}, "rejected", d.rejected)


questions = make_questions(200, SEED)
rows, report = [], {}
for load, (qps, burst) in LOADS.items():
    times = arrivals(len(questions), qps, burst)
    runs = run_all(questions, times, routes=(*ROUTES, "closed_book"))
    metrics = {r: summarize(runs[r]) for r in runs}
    d = select_route({r: metrics[r] for r in ROUTES}, LIMITS, L_L, L_C)
    print(load)
    for r, m in metrics.items():
        good = slo_goodput(runs[r], LIMITS.max_p95_s, times[-1])
        print(f"  {r:13} Q={m.quality:.3f} p95={m.p95_s:6.2f}s cost={m.cost_usd:.4f} stale={m.stale_rate:.4f} "
              f"timeouts={sum(x.timed_out for x in runs[r]):4} goodput={good:.2f}/s")
        if load != "calm 2/s" and r != "closed_book":      # keep raw output small
            rows += [{"load": load, "route": r, "qid": x.qid, "slice": x.slice, "used": x.route_used, "correct": x.correct,
                      "stale": x.stale, "latency_s": round(x.latency_s, 3), "cost_usd": round(x.cost_usd, 5)} for x in runs[r]]
    show("decision", d)
    diff, se = paired_difference([x.correct for x in runs["rag"]], [x.correct for x in runs["hybrid"]])
    print(f"  hybrid - rag quality: {diff:+.3f} +/- {1.96 * se:.3f} (95%, paired);  tie cost weight:",
          tie_lambda_c(metrics["rag"], metrics["hybrid"], L_L))
    slices = {}
    for s in SLICES:
        part = {r: summarize([x for x in runs[r] if x.slice == s]) for r in ROUTES}
        slices[s] = {"quality": {r: round(m.quality, 3) for r, m in part.items()},
                     "stale": {r: round(m.stale_rate, 3) for r, m in part.items()},
                     "best_utility": max(part, key=lambda r: utility(part[r], L_L, L_C)),
                     "best_quality": max(part, key=lambda r: part[r].quality)}
        print(f"    {s:18}", slices[s])
    report[load] = {"metrics": {r: asdict(m) for r, m in metrics.items()}, "selected": d.selected,
                    "rejected": d.rejected, "slices": slices, "hybrid_minus_rag": [diff, 1.96 * se]}

qps, burst = LOADS["busy 5/s"]
times = arrivals(len(questions), qps, burst)
print("Router threshold and drift (busy load). Error = the chosen route was wrong and the other was right.")
report["router"] = {}
for shift in (0.0, 0.25, -0.25):
    qs = make_questions(200, SEED, signal_shift=shift)
    for th in (0.35, 0.55, 0.75):
        runs = run_all(qs, times, threshold=th)
        other = {"rag": "long_context", "long_context": "rag"}
        err = sum(not h.correct and runs[other[h.route_used]][i].correct for i, h in enumerate(runs["hybrid"])) / len(qs)
        m = summarize(runs["hybrid"])
        v = {"lc_share": round(sum(x.route_used != "rag" for x in runs["hybrid"]) / len(qs), 3),
             "router_error": round(err, 3), "quality": round(m.quality, 3), "p95_s": round(m.p95_s, 2),
             "cost_usd": round(m.cost_usd, 4)}
        report["router"][f"shift{shift:+}/th{th}"] = v
        print(f"  shift={shift:+.2f} threshold={th}", v)

print("How much of the decision is the reader assumption? (busy load)")
report["dilution"] = {}
for dil in (100_000, 400_000, math.inf):
    m = {r: summarize(x) for r, x in run_all(questions, times, Assumptions(dilution_tokens=dil)).items()}
    d = select_route(m, LIMITS, L_L, L_C)
    report["dilution"][str(dil)] = {"quality": {r: round(x.quality, 3) for r, x in m.items()}, "selected": d.selected}
    print(f"  dilution={dil}", report["dilution"][str(dil)], d.rejected)

path = labkit.write_run(LAB, "routes", rows, {
    "question": "Does one route dominate every slice once work, freshness, failures and load are counted?",
    "workload": {"questions": len(questions), "seed": SEED, "loads": {k: list(v) for k, v in LOADS.items()}},
    "aggregated_metrics": report,
    "known_limitations": ["raw.jsonl omits the calm load and the closed_book control",
                          "simulated service and reader", "slice quality differences partly follow from assumptions"],
})
print(f"wrote {len(rows)} rows to {path}")
