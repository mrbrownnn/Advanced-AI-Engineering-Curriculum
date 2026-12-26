"""Lab E experiment: same arrivals, different delays, targets, sensors and bursts.

    python experiments/run_replay.py
    LAB_IMPL=solution python experiments/run_replay.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

import calculator as calc  # noqa: E402
from autoscaler import HpaController, KpaController, summarize  # noqa: E402
from cluster import Scenario, needed_pods, simulate  # noqa: E402

SEEDS, MEANINGFUL = 10, 0.05     # declared effect size: 5 points of offered miss
BASE = Scenario()
FAST = replace(BASE, metric_delay_s=7, actuation_s=7, startup_s=22)


def hpa(target=3.5):
    return lambda: HpaController(target)


VARIANTS = {
    "baseline": (BASE, hpa()),
    "half_delays": (FAST, hpa()),
    "lower_target": (BASE, hpa(2.5)),
    "half_sensor_only": (replace(BASE, metric_delay_s=7), hpa()),
    "half_startup_only": (replace(BASE, startup_s=22), hpa()),
    "kpa": (BASE, lambda: KpaController(3.5)),
    "missing_30pct": (replace(BASE, missing_prob=0.3), hpa()),
    "short_burst": (replace(BASE, burst_len=30), hpa()),
    "short_burst_lower_target": (replace(BASE, burst_len=30), hpa(2.5)),
    "calm": (replace(BASE, burst_rate=3.0), hpa()),
    "calm_lower_target": (replace(BASE, burst_rate=3.0), hpa(2.5)),
}

rows, summary = [], {}
for name, (scenario, make) in VARIANTS.items():
    cell = []
    for seed in range(SEEDS):
        out = simulate(scenario, make(), seed=seed)
        m = summarize(out, needed_pods(scenario.burst_rate), scenario.burst_start)
        m.update({f"n_{k}": v for k, v in out["counts"].items()})
        cell.append(m)
        rows.append({"variant": name, "seed": seed, **m})
        if seed == 0:
            rows += [{"variant": name, "seed": 0, **r} for r in out["timeline"][::5]]
    mean = {k: float(np.mean([c[k] for c in cell])) for k in cell[0] if all(c[k] is not None for c in cell)}
    mean["reached_capacity_runs"] = sum(c["time_to_capacity"] is not None for c in cell)
    summary[name] = mean
    print(f"{name:26s} miss={mean['offered_miss']:.3f} ttc={mean.get('time_to_capacity', float('nan')):.0f} "
          f"peak_q={mean['peak_queue']:.0f} idle_rs={mean['idle_replica_s']:.0f} replica_s={mean['replica_s']:.0f}")

t_cap = calc.time_to_capacity(BASE.metric_delay_s, BASE.actuation_s, BASE.startup_s)
summary["fluid_prediction"] = {"t_cap_s": t_cap, "backlog_at_t_cap": calc.backlog(BASE.burst_rate, BASE.initial_pods, t_cap),
                               "note": "one-step, no rejections or cancellations"}
effect = {v: summary["baseline"]["offered_miss"] - summary[v]["offered_miss"] for v in ("half_delays", "lower_target")}
summary["decision"] = {**effect, "difference": effect["half_delays"] - effect["lower_target"],
                       "meaningful": MEANINGFUL}
print(summary["fluid_prediction"])
print(summary["decision"])

path = labkit.write_run(LAB, "replay", rows, {
    "question": "Does cutting detection and startup delay remove more offered misses than a lower target?",
    "workload": {"seeds": SEEDS, "scenario": BASE.__dict__},
    "aggregated_metrics": summary,
    "known_limitations": ["synthetic fixed-slot service, not a GPU benchmark", "no scale-rate limits"],
})
print(f"wrote {path}")
