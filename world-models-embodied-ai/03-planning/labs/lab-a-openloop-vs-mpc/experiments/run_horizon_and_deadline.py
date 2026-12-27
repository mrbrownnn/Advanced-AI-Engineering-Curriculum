"""Lab A experiment 2: horizon, late plans, and budget on a pendulum swing-up.

Two kinds of time appear. `measured` latency is your CPU running NumPy. The deadline
study uses ASSUMED times: a control period of 50 ms and 0.8 ms per batched model step.

    python experiments/run_horizon_and_deadline.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from cem import CEMConfig  # noqa: E402
from control import decision_ms, model_steps, periods_late, run_mpc  # noqa: E402
from plants import HANGING, pendulum_cost, pendulum_step, pendulum_task  # noqa: E402

STEPS, SEEDS, PERIOD_MS, STEP_MS = 120, range(3), 50.0, 0.8
rows, table = [], {}


def cell(name, bias=0.0, terminal=False, late=0, use_age=False, warm_start=True, **cfg):
    cfg = CEMConfig(**{"horizon": 20, "iterations": 4, "std0": 0.7, "std_min": 0.05, **cfg})
    returns, latency = [], []
    for seed in SEEDS:
        log = run_mpc(pendulum_step, pendulum_task(bias, terminal), HANGING, STEPS, cfg, seed,
                      late=late, use_age=use_age, warm_start=warm_start)
        returns.append(-sum(float(pendulum_cost(r["state"], r["action"])) for r in log))
        latency += [r["plan_ms"] for r in log]
        rows.append({"cell": name, "seed": seed, "real_return": returns[-1], "bias": bias, "terminal": terminal,
                     "late": late, "use_age": use_age, "warm_start": warm_start, "H": cfg.horizon,
                     "N": cfg.samples, "I": cfg.iterations, "model_steps": model_steps(cfg)})
    p50, p99 = np.percentile(latency, [50, 99])
    table[name] = {"return_mean": float(np.mean(returns)), "return_min": min(returns), "return_max": max(returns),
                   "model_steps": model_steps(cfg), "assumed_ms": decision_ms(cfg, STEP_MS), "late": late,
                   "measured_ms_p50": float(p50), "measured_ms_p99": float(p99)}
    print(f"{name:44s} return {np.mean(returns):7.1f} [{min(returns):7.1f}, {max(returns):7.1f}]  "
          f"model steps {model_steps(cfg):6d}  measured p50 {p50:5.2f} p99 {p99:5.2f} ms")


print("-- horizon, plan always on time --")
for bias in (0.0, 0.1):
    for terminal in (False, True):
        for h in (5, 20, 40) if terminal else (5, 10, 20, 40, 80):
            cell(f"H={h} bias={bias} terminal={terminal}", bias, terminal, horizon=h)
cell("H=80 bias=0.0 terminal=False, 4x samples", horizon=80, samples=800, elites=80)

print(f"-- plan late, H=20: assumed {STEP_MS} ms per batched step, period {PERIOD_MS} ms --")
for iterations in (3, 4, 8):
    late = periods_late(decision_ms(CEMConfig(horizon=20, iterations=iterations), STEP_MS), PERIOD_MS)
    cell(f"I={iterations} if it were on time", iterations=iterations)
    if late:
        for use_age in (False, True):
            cell(f"I={iterations} late={late} use_age={use_age}", late=late, use_age=use_age, iterations=iterations)

print("-- warm start and samples, H=20 --")
for warm in (True, False):
    for n, i in ((50, 1), (200, 1), (200, 4)):
        cell(f"N={n} I={i} warm={warm}", warm_start=warm, samples=n, iterations=i, elites=max(5, n // 10))

path = labkit.write_run(LAB, "horizon-and-deadline", rows, {
    "question": "When do a longer horizon and more planning stop paying?",
    "workload": {"configuration": f"torque-limited pendulum from hanging, {STEPS} steps of 50 ms"},
    "aggregated_metrics": table,
    "confidence": {"method": "range over CEM seeds", "confidence_level": None, "intervals": "min and max in the table"},
    "known_limitations": [f"lateness is simulated from {STEP_MS} ms per batched step and a {PERIOD_MS} ms period",
                          "measured latency is NumPy on this CPU, not a GPU planner",
                          "terminal value is hand-written, not learned"]})
print(f"wrote {len(rows)} rows to {path}")
