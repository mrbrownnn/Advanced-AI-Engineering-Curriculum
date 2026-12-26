"""Lab D experiment: replay statistics, two search policies, a protected sample.

Writes results/<stamp>-campaign/{raw.jsonl,result.yaml}.
    python experiments/run_campaign.py
    LAB_IMPL=solution python experiments/run_campaign.py
"""
import pathlib
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-generators-and-shrinking")
import numpy as np  # noqa: E402

from bugged_replay import race_replay  # noqa: E402
from campaign import run_campaign, severity_weights, weighted_yield, workload_estimate  # noqa: E402
from campaign_space import TARGET  # noqa: E402
from oracle import violations  # noqa: E402
from payments import run, show  # noqa: E402
from stats import clopper_pearson, zero_failure_upper  # noqa: E402

BUDGETS, SEEDS, REPLAYS = (60, 200, 800), range(30), 20
rows, summary = [], {}

# 1. The timing race: one seed at two sizes, then many seeds.
for n in (20, 200):
    replays = race_replay(n, 163)
    k = sum(r["reproduced"] for r in replays)
    rows.extend({"part": "replay", "n": n, "index": i, **r} for i, r in enumerate(replays))
    summary[f"race_seed163_n{n}"] = {"k": k, "n": n, "rate": k / n, "interval": clopper_pearson(k, n),
                                     "distinct_latencies": len({r["latency_ms"] for r in replays})}
rates = [sum(r["reproduced"] for r in race_replay(400, s)) / 400 for s in range(60)]
summary["race_60_seeds_n400"] = {"mean_rate": float(np.mean(rates)), "sd_rate": float(np.std(rates, ddof=1)),
                                 "binomial_sd_at_0.328": float(np.sqrt(0.328 * 0.672 / 400))}

# 2. Two policies, same budgets, same seeds.
results = {}
for budget in BUDGETS:
    for policy in ("coverage", "risk"):
        start = time.perf_counter()
        ys, found, ncases, everything = [], [], [], {}
        for seed in SEEDS:
            r = run_campaign(policy, budget, seed)
            y = weighted_yield(r["clusters"], severity_weights(r["clusters"]), budget)
            ys.append(y)
            found.append(len(r["clusters"]))
            ncases.append(len(r["cases"]))
            everything.update(r["clusters"])
            rows.append({"part": "campaign", "policy": policy, "budget": budget, "seed": seed,
                         "yield": y, "cost": r["cost"], "cases": len(r["cases"]),
                         "clusters": sorted(map(list, r["clusters"]))})
        results[budget, policy] = (np.array(ys), everything)
        summary[f"budget{budget}_{policy}"] = {
            "mean_yield": round(float(np.mean(ys)), 4), "mean_clusters": round(float(np.mean(found)), 2),
            "mean_cases": round(float(np.mean(ncases)), 1), "union_clusters": len(everything),
            "seconds": round(time.perf_counter() - start, 2)}
    diff = results[budget, "risk"][0] - results[budget, "coverage"][0]
    boot = np.random.default_rng(0).choice(diff, (4000, diff.size)).mean(axis=1)
    a, b = set(results[budget, "risk"][1]), set(results[budget, "coverage"][1])
    summary[f"budget{budget}_risk_minus_coverage"] = {
        "mean_yield_difference": round(float(diff.mean()), 4),
        "bootstrap_95": [round(float(x), 4) for x in np.quantile(boot, [0.025, 0.975])],
        "seeds_risk_better": int((diff > 0).sum()), "seeds_tied": int((diff == 0).sum()),
        "clusters_both": len(a & b), "only_risk": sorted(map(list, a - b)), "only_coverage": sorted(map(list, b - a))}

# 3. Confirmation: fixed discovered cases, fresh replays (scripted faults).
confirm = {}
for cluster, trace in results[BUDGETS[-1], "risk"][1].items():
    k = sum(cluster in {(v.invariant, v.boundary) for v in violations(run(trace, TARGET))} for _ in range(REPLAYS))
    confirm["/".join(cluster)] = f"{k}/{REPLAYS}"
    rows.append({"part": "confirmation", "cluster": list(cluster), "k": k, "n": REPLAYS, "trace": show(trace)})
summary["confirmation"] = confirm

# 4. Protected workload sample, and what a clean run of the same size would allow.
w = workload_estimate(3000, seed=0)
rows.append({"part": "workload", **w})
search_cases = [c for seed in SEEDS for c in run_campaign("risk", BUDGETS[-1], seed)["cases"]]
summary["workload"] = {**w, "rate": w["k"] / w["n"]}
summary["search_failure_fraction"] = sum(bool(c["clusters"]) for c in search_cases) / len(search_cases)
summary["clean_run_bound_n3000"] = zero_failure_upper(3000)

for key, value in summary.items():
    print(key, value)
path = labkit.write_run(LAB, "campaign", rows, {
    "question": "Does the risk-weighted portfolio beat the coverage baseline on unique weighted yield per cost?",
    "workload": {"configuration": f"toy payment service; budgets {BUDGETS}, {len(SEEDS)} seeds; synthetic"},
    "aggregated_metrics": summary,
    "confidence": {"method": "percentile bootstrap over seeds (yield); Clopper-Pearson (rates)",
                   "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["toy model and declared fault costs", "severity weights are a risk policy",
                          "workload fault rates are assumed, not measured"],
})
print(f"wrote {len(rows)} rows to {path}")
