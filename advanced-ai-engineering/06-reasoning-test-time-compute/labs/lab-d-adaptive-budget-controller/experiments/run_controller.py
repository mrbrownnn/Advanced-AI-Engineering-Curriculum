"""Lab D experiment: equal-budget replay, leakage, shift, and a loaded test.

    python experiments/run_controller.py --max-group-drop 0.02 --deadline 8
Choose the group constraint and the deadline BEFORE you run.
"""
import argparse
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-self-consistency-passk")
from policy_eval import compare, outcome_ledger, replay, slo_report, uniform_mix  # noqa: E402
from router import audit_features, bin_of, choose_routes, fit_table  # noqa: E402
from serving import serve  # noqa: E402
from stopping import vote_with_stop  # noqa: E402
from workload import (ALLOWED_ROOTS, DECISION_MS, FEATURES, FORBIDDEN_ROOTS, LINEAGE,  # noqa: E402
                      ORCHESTRATION_S, STRATEGIES, make_requests)

ap = argparse.ArgumentParser()
ap.add_argument("--max-group-drop", type=float, default=0.02)
ap.add_argument("--deadline", type=float, default=8.0)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--n", type=int, default=6000)
ap.add_argument("--raw-all", action="store_true", help="write every raw row; the default keeps a subset")
args = ap.parse_args()

train, test = make_requests(args.n, 1), make_requests(args.n, 2)
shifted = make_requests(args.n, 3, shifted=True)
print("feature audit:", audit_features(FEATURES, LINEAGE, decision_ms=DECISION_MS, allowed_roots=ALLOWED_ROOTS,
                                       forbidden_roots=FORBIDDEN_ROOTS))
ROUTERS = {"proxy": ("hardness_proxy", [.2, .35, .5, .65]), "prompt_tokens": ("prompt_tokens", [200, 400, 600]),
           "leaky catalog_tag": ("catalog_tag", [.5])}
points = {s: (lambda r: (r["work"], r["accuracy"]))(replay(train, {q.request_id: s for q in train})) for s in STRATEGIES}
CHEAPEST = min(w for w, _ in points.values())
print("uniform strategies on train (work, accuracy):", {s: (round(w, 2), round(a, 3)) for s, (w, a) in points.items()})


def ci(d, seed=0):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(800, len(d)))
    return [float(v) for v in np.quantile(d[idx].mean(axis=1), [.025, .975])]


def draw_mix(log, mix, seed):
    """Assign each request a strategy by a seeded coin flip."""
    names = sorted(mix)
    picks = np.random.default_rng([seed, 9]).choice(len(names), size=len(log), p=[mix[s] for s in names])
    return {r.request_id: names[i] for r, i in zip(log, picks)}


def expected_mix(log, mix):
    """Replay-style numbers of the coin-flip policy, without the noise of one flip."""
    parts = {s: replay(log, {r.request_id: s for r in log}) for s in mix}
    return {"accuracy": sum(p * parts[s]["accuracy"] for s, p in mix.items()),
            "work": sum(p * parts[s]["work"] for s, p in mix.items()),
            "groups": {g: sum(p * parts[s]["groups"][g] for s, p in mix.items()) for g in ("g0", "g1")}}


raw, frontier, loaded = [], [], []
for name, (feature, edges) in ROUTERS.items():
    table, shares = fit_table(train, feature, edges)
    for budget in (1.5, 2.0, 3.0, 4.0):
        routes = choose_routes(table, shares, budget)
        for pop, log in (("test", test), ("shifted", shifted)):
            assign = {r.request_id: routes[bin_of(r.features[feature], edges)] for r in log}
            res = replay(log, assign)
            mix = uniform_mix(points, max(res["work"], CHEAPEST))
            base = expected_mix(log, mix)
            c = compare(res, base, budget_tol=.05, max_group_drop=args.max_group_drop)
            diff = [r.outcomes[assign[r.request_id]].correct - sum(p * r.outcomes[s].correct for s, p in mix.items()) for r in log]
            row = {"router": name, "budget": budget, "population": pop, "routes": {int(b): s for b, s in routes.items()},
                   "accuracy": res["accuracy"], "work": res["work"], "groups": res["groups"], "uniform_mix": mix,
                   "uniform_accuracy": base["accuracy"], "uniform_work": base["work"], "gain_ci": ci(diff), **c}
            if pop == "test":
                row["predicted_accuracy"] = sum(shares[b] * table[b][s]["acc"] for b, s in routes.items())
            frontier.append(row)
            print(f"{name:18s} B={budget:.1f} {pop:8s} acc={res['accuracy']:.3f} work={res['work']:.2f} | uniform "
                  f"acc={base['accuracy']:.3f} work={base['work']:.2f} | gain={c['gain']:+.3f} "
                  f"[{row['gain_ci'][0]:+.3f},{row['gain_ci'][1]:+.3f}] equal={c['equal_budget']} regressed={c['regressed']} "
                  f"{list(row['routes'].values())}")

# Per-route ledger and value calibration of the admissible router at one budget.
feature, edges = ROUTERS["proxy"]
table, shares = fit_table(train, feature, edges)
routes = choose_routes(table, shares, 3.0)
calib = []
for b in sorted(table):
    rs = [r for r in test if bin_of(r.features[feature], edges) == b]
    os = [r.outcomes[routes[b]] for r in rs]
    led = [outcome_ledger(list(o.branches), o.verifier_s, ORCHESTRATION_S, args.workers) for o in os]
    calib.append({"bin": b, "strategy": routes[b], "n": len(rs), "g1_share": float(np.mean([r.group == "g1" for r in rs])),
                  "predicted_acc": table[b][routes[b]]["acc"], "observed_acc": float(np.mean([o.correct for o in os])),
                  "mean_hidden_hardness": {g: float(np.mean([r.hidden["hardness"] for r in rs if r.group == g] or [np.nan])) for g in ("g0", "g1")},
                  "work_s": float(np.mean([x["accelerator_s"] for x in led])), "idle_path_s": float(np.mean([x["path_s"] for x in led]))})
    print("route", {k: round(v, 3) if isinstance(v, float) else v for k, v in calib[-1].items()})

# Loaded test: the same two policies plus direct, at the same mean arrival rate.
for rate in (0.8, 1.5, 1.9):
    for burst in (False, True):
        log = make_requests(3000, 4, rate_rps=rate, burst=burst)
        adaptive = {r.request_id: routes[bin_of(r.features[feature], edges)] for r in log}
        mix = uniform_mix(points, max(replay(log, adaptive)["work"], CHEAPEST))
        for pname, assign in (("adaptive", adaptive), ("uniform", draw_mix(log, mix, 4)),
                              ("direct", {r.request_id: "direct" for r in log})):
            recs = serve(log, assign, workers=args.workers, deadline_s=args.deadline, orchestration_s=ORCHESTRATION_S)
            horizon = max(r.arrival_s for r in log) + args.deadline
            rep = slo_report(recs, horizon)
            util = sum(r["executed_s"] for r in recs) / horizon / args.workers
            by_group = {g: slo_report([r for r in recs if r["group"] == g], horizon)["accuracy_all"] for g in ("g0", "g1")}
            loaded.append({"rate_rps": rate, "burst": burst, "policy": pname, "utilization": util, **rep, "accuracy_by_group": by_group})
            raw += [{"rate_rps": rate, "burst": burst, "policy": pname, **r} for r in recs if args.raw_all or r["id"] < 400]
            print(f"load rate={rate} burst={burst!s:5s} {pname:8s} util={util:.2f} goodput={rep['goodput_rps']:.3f}/s "
                  f"acc_all={rep['accuracy_all']:.3f} delivered={rep['delivered']:.3f} waste={rep['waste_share']:.3f} "
                  f"p95={rep['p95_latency_s']:.1f}s groups={ {g: round(v, 2) for g, v in by_group.items()} }")

# Exact early stop: votes saved when samples are drawn one after another.
rng, saved = np.random.default_rng(6), {}
for p in (.9, .6, .3):
    used = [vote_with_stop([("gold" if u < p else f"w{int(u * 997) % 4}") for u in rng.random(6)], 6)[1] for _ in range(2000)]
    saved[p] = 6 - float(np.mean(used))
print("exact stop, mean votes saved of 6:", {k: round(v, 2) for k, v in saved.items()})

path = labkit.write_run(LAB, "controller", raw, {
    "question": "Does a leakage-free adaptive policy beat the best feature-free policy at equal work, and under load?",
    "workload": {"requests": args.n, "workers": args.workers, "deadline_s": args.deadline, "max_group_drop": args.max_group_drop},
    "aggregated_metrics": {"replay": frontier, "routes_at_budget_3": calib, "loaded": loaded,
                           "votes_saved_of_6": {str(k): v for k, v in saved.items()}},
    "confidence": {"method": "percentile bootstrap over requests, paired", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["synthetic workload: hardness, proxy noise and group bias were chosen by the author",
                          "every request logs all strategies; a real log needs exploration or a replay run",
                          "raw.jsonl holds the first 400 requests of each loaded run unless --raw-all",
                          "identical workers, no batching, instant cancellation"],
})
print(f"wrote {len(raw)} rows to {path}")
