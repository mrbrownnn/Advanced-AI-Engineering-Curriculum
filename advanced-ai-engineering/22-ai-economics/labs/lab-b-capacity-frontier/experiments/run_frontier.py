"""LAB B experiment: measure mu on the toy fleet, then sweep volume and PAR.

Writes results/<stamp>-frontier/{raw.jsonl,result.yaml}. Prices are synthetic and
latency is SIMULATED.
    python experiments/run_frontier.py
    LAB_IMPL=solution python experiments/run_frontier.py
"""
import json
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from capacity import (Plan, capacity_margin, cps_api, cps_self, first_win, replicas,  # noqa: E402
                      utilization, win_intervals)
from fleet_sim import simulate  # noqa: E402
from slo_capacity import p95, sustainable_rate  # noqa: E402

cfg = json.loads((LAB / "fixtures" / "plan.json").read_text())
sim = {k: cfg[k] for k in ("slots", "mean_service_s", "sigma", "seed")}
sim["n"] = cfg["requests"]
rows, agg = [], {}

mu = sustainable_rate(lambda r: simulate(r, **sim), cfg["slo_p95_s"])
agg["measured_mu_tasks_per_s"] = mu
print(f"simulated mu at P95 <= {cfg['slo_p95_s']}s: {mu:.3f} tasks/s "
      f"(slot-limited peak {cfg['slots'] / cfg['mean_service_s']:.3f})")

base = Plan()
for par in (1.5, 3.0, 4.0):
    plan = replace(base, par=par)
    for n in range(2_000_000, 15_000_001, 250_000):
        rows.append({"par": par, "tasks": n, "replicas": replicas(n, plan),
                     "utilization": utilization(n, plan), "margin": capacity_margin(n, plan),
                     "cps_self": float(cps_self(n, plan)), "cps_api": float(cps_api(plan))})
    runs = win_intervals(1, 40_000_000, plan)
    agg[f"par_{par}"] = {"first_win": runs[0][0] if runs else None, "win_runs_to_40M": runs[:6]}
    print(f"PAR {par}: first win {agg[f'par_{par}']['first_win']}, runs {runs[:4]}")

fine = []
for i in range(0, 77):
    par = round(1.2 + 0.05 * i, 2)
    fine.append((par, first_win(replace(base, par=par))))
    rows.append({"par": par, "first_win": fine[-1][1]})
flat = sum(1 for (_, a), (_, b) in zip(fine, fine[1:]) if a == b)
down = sum(1 for (_, a), (_, b) in zip(fine, fine[1:]) if a and b and b < a)
agg["fine_par_sweep"] = {"steps": len(fine) - 1, "steps_with_no_change": flat, "steps_down": down,
                         "no_win_below_100M_from_par": next((p for p, w in fine if w is None), None)}
print("fine PAR sweep:", agg["fine_par_sweep"])

# How much does the headroom rule buy at the peak of 8M tasks/month?
for par in (1.5, 3.0, 4.0):
    plan = replace(base, mu=round(mu, 2), par=par)
    n = 8_000_000
    peak = n / plan.month_s * par
    planned = replicas(n, plan)
    no_headroom = replicas(n, replace(plan, headroom=1.0, r_min=1))
    for count in sorted({planned, no_headroom, max(1, no_headroom - 1)}, reverse=True):
        latency = p95(simulate(peak, replicas=count, **{**sim, "n": 20_000}))
        rows.append({"check": "peak", "par": par, "replicas": count, "planned": planned,
                     "no_headroom": no_headroom, "p95_s": latency})
        print(f"PAR {par} peak {peak:.2f}/s on {count} replicas (plan {planned}, "
              f"h=1 {no_headroom}): simulated P95 {latency:.2f}s")

path = labkit.write_run(LAB, "frontier", rows, {
    "question": "Does the first self-hosting win move to higher volume as PAR rises?",
    "workload": {"configuration": "Lesson 22.2 synthetic fixture; volume and PAR sweeps"},
    "aggregated_metrics": agg,
    "known_limitations": ["synthetic prices", "toy FIFO simulator for mu, not a measured model server",
                          "no lead time, contract minimum or failure capacity"],
})
print(f"wrote {len(rows)} rows to {path}")
