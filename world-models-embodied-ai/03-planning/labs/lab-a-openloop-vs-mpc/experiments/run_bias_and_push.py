"""Lab A experiment 1: which errors does replanning remove? The cart, three controllers.

    python experiments/run_bias_and_push.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from cem import CEMConfig  # noqa: E402
from control import run_mpc, run_open_loop  # noqa: E402
from plants import cart_step, cart_task  # noqa: E402

STEPS, SEEDS, TAIL, S0 = 80, range(5), 20, np.zeros(1)
PUSH = {5: np.array([-0.1])}
CASES = [("arrive", 15, b, False) for b in (0.0, 0.01, 0.02, 0.05)]      # bias sweep
CASES += [("arrive", 15, 0.0, True)]                                       # push only
CASES += [("arrive", h, 0.02, False) for h in (5, 10, 30)]                 # horizon sweep, planner aims at the end
CASES += [("track", h, 0.02, False) for h in (5, 15, 30)]                  # same, planner pays at every step


def run(mode, objective, horizon, bias, push, seed):
    task, cfg = cart_task(bias, objective), CEMConfig(horizon=horizon)
    pushes = PUSH if push else None
    if mode == "open-loop":
        return run_open_loop(cart_step, task, S0, STEPS, cfg, seed, pushes)
    return run_mpc(cart_step, task, S0, STEPS, cfg, seed, pushes, offset_free=mode == "offset-free")


rows, table = [], {}
print(f"error = goal - position, mean of the last {TAIL} of {STEPS} steps; mean [min, max] over {len(SEEDS)} seeds")
for objective, horizon, bias, push in CASES:
    key = f"{objective} H={horizon} b={bias} push={push}"
    table[key], line = {"H*b": horizon * bias}, []
    for mode in ("open-loop", "mpc", "offset-free"):
        errors = []
        for seed in SEEDS:
            log = run(mode, objective, horizon, bias, push, seed)
            errors.append(1 - float(np.mean([r["next_state"][0] for r in log[-TAIL:]])))
            rows.append({"objective": objective, "H": horizon, "bias": bias, "push": push, "mode": mode,
                         "seed": seed, "final_error": errors[-1]})
        table[key][mode] = {"mean": float(np.mean(errors)), "min": min(errors), "max": max(errors)}
        line.append(f"{mode} {np.mean(errors):6.3f} [{min(errors):6.3f}, {max(errors):6.3f}]")
    print(f"{key:36s} H*b {horizon * bias:.2f}  " + "  ".join(line))

path = labkit.write_run(LAB, "bias-and-push", rows, {
    "question": "Which errors does replanning remove, and which need a bias estimate?",
    "workload": {"configuration": f"1-D cart, {STEPS} steps, CEM defaults, push -0.1 at step 5"},
    "aggregated_metrics": table,
    "confidence": {"method": "range over CEM seeds", "confidence_level": None, "intervals": "min and max in the table"},
    "known_limitations": ["toy plant with a constant additive bias", "noise comes only from CEM sampling"]})
print(f"wrote {len(rows)} rows to {path}")
