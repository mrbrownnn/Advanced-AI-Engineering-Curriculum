"""Lab D experiment 1: a fitted, bounded policy against copied intervals. SIMULATED job.

    python experiments/run_policies.py
"""
import math
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from cluster import Job, Policy, bursty_failures, independent_failures, simulate  # noqa: E402
from economics import choose_interval, fit_mtbf, gap_variation  # noqa: E402

DAY, MTBF, RUNS = 86400, 8 * 3600, 24
HORIZON = 30 * DAY
FAILURES = {"independent": independent_failures, "bursty": bursty_failures}
JOBS = {"fast storage": Job(upload=300), "slow storage": Job(upload=2700),
        "slow storage, 10% failed uploads": Job(upload=2700, upload_failure=0.1)}

rows, summary = [], {}
for fname, make in FAILURES.items():
    log = make(np.random.default_rng(1000), MTBF, 60 * DAY)         # an older log; the test logs are different
    mtbf = fit_mtbf(log, 60 * DAY)
    print(f"{fname}: fitted MTBF {mtbf / 3600:.2f} h from {len(log)} failures, gap variation {gap_variation(log):.2f}")
    tests = [make(np.random.default_rng(i), MTBF, HORIZON) for i in range(RUNS)]
    for jname, job in JOBS.items():
        fitted = choose_interval(job.stall, mtbf, job.upload)
        arms = {f"fitted ({fitted / 60:.0f} min), 1 in flight": Policy(fitted, 1),
                "copied 20 min, open queue": Policy(1200), "copied 20 min, 1 in flight": Policy(1200, 1),
                "copied 5 min, 1 in flight": Policy(300, 1), "copied 4 h, 1 in flight": Policy(14400, 1)}
        lost = {}
        for name, policy in arms.items():
            runs = [simulate(policy, job, f, HORIZON, seed=i) for i, f in enumerate(tests)]
            rows += [{"failures": fname, "job": jname, "policy": name, "run": i, **r} for i, r in enumerate(runs)]
            lost[name] = np.array([1 - r["useful"] for r in runs])
            base = next(iter(lost.values()))
            diff = lost[name] - base        # paired: the same failure log
            boot = np.random.default_rng(0).integers(0, RUNS, (2000, RUNS))
            low, high = np.percentile(diff[boot].mean(1), [2.5, 97.5])
            s = {"waste": float(lost[name].mean()), "minus_fitted": float(diff.mean()), "ci95": [float(low), float(high)],
                 "crashes": sum(r["crashes"] for r in runs), "false_claims": sum(r["false_claims"] for r in runs),
                 "overstated_hours_per_crash": sum(r["overstated_hours"] for r in runs) / max(1, sum(r["crashes"] for r in runs)),
                 "deepest_queue": max(r["deepest_queue"] for r in runs),
                 "age_at_crash_min": float(np.mean([r["mean_age_at_crash"] for r in runs]) / 60)}
            summary[f"{fname} / {jname} / {name}"] = s
            print(f"{fname:11s} {jname:33s} {name:30s} waste {s['waste']:.4f}  minus fitted {s['minus_fitted']:+.4f} "
                  f"[{low:+.4f}, {high:+.4f}]  queue {s['deepest_queue']:4d}  age at crash {s['age_at_crash_min']:6.0f} min  "
                  f"staged but not durable at {s['false_claims']}/{s['crashes']} crashes")
        if jname == "fast storage":
            sweep = {m: float(np.mean([1 - simulate(Policy(60 * m, 1), job, f, HORIZON)["useful"] for f in tests]))
                     for m in (5, 10, 15, 20, 25, 30, 45, 60)}
            summary[f"{fname} / sweep"] = sweep
            print("  sweep, minutes -> waste:", {k: round(v, 4) for k, v in sweep.items()})
calm = Job(upload=2700, drag=0.0)
value = float(np.mean([1 - simulate(Policy(1200, math.inf), calm, independent_failures(
    np.random.default_rng(i), MTBF, HORIZON), HORIZON)["useful"] for i in range(RUNS)]))
summary["independent / slow storage without drag / copied 20 min, open queue"] = {"waste": value}
print(f"open queue, slow storage, but snapshots in flight cost no speed: waste {value:.4f}")
path = labkit.write_run(LAB, "policies", rows, {
    "question": "Does a fitted interval with a bounded queue waste less than a copied interval?",
    "workload": {"configuration": f"{RUNS} simulated 30-day jobs per cell, true MTBF {MTBF / 3600:.0f} h"},
    "aggregated_metrics": summary,
    "confidence": {"method": "bootstrap over paired failure logs", "confidence_level": 0.95, "intervals": "ci95"},
    "known_limitations": ["simulated job, storage, and failures", "the stall and the drag are assumed constants",
                          "waste is a share of elapsed time, not of useful time"]})
print(f"wrote {len(rows)} rows to {path}")
