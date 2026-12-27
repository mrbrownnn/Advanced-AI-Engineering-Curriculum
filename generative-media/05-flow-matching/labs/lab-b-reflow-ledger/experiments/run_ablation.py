"""Lab B experiment 2: number of pairs, solver steps for the pairs, training length, rounds.

One base model, one change at a time from (20000 pairs, 32 steps, 1000 training steps).

    python experiments/run_ablation.py
"""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-nfe-frontier")
torch.set_num_threads(1)
from common import BATCH, NOISE, curve, reflow_round, train_base  # noqa: E402
from reflow import forward_equivalents, straightness  # noqa: E402
from solvers import euler, time_grid  # noqa: E402

ARMS = {"reference": (20_000, 32, 1000), "2 solver steps": (20_000, 2, 1000), "4 solver steps": (20_000, 4, 1000),
        "8 solver steps": (20_000, 8, 1000), "300 pairs": (300, 32, 1000), "2000 pairs": (2000, 32, 1000),
        "100 training steps": (20_000, 32, 100), "300 training steps": (20_000, 32, 300)}


def rms_gap(a, b):
    return float((a - b).square().sum(1).mean().sqrt())


base, _ = train_base(0)
accurate = euler(base, NOISE, time_grid(128))[-1]
rows = []


def report(name, model, generation_steps, cost):
    out, distances = euler(model, NOISE, time_grid(32))[-1], curve(model)
    teacher = euler(base, NOISE, time_grid(generation_steps))[-1]
    rows.append({"arm": name, "straightness": straightness(model, NOISE[:1000]), "forward_equivalents": cost,
                 "sliced_w2": {str(k): v for k, v in distances.items()},
                 "gap_to_pair_solver": rms_gap(out, teacher), "gap_to_accurate_solver": rms_gap(out, accurate)})
    r = rows[-1]
    print(f"{name:20s} S {r['straightness']:.3f}  cost {cost / 1e6:.2f}M  sliced W2 "
          + "  ".join(f"NFE {n}: {d:.3f}" for n, d in distances.items())
          + f"  | endpoint gap to its own pair solver {r['gap_to_pair_solver']:.2f}, to an accurate solve "
            f"{r['gap_to_accurate_solver']:.2f}")


report("base", base, 32, 0.0)
for name, (pairs, generation_steps, train_steps) in ARMS.items():
    student, _ = reflow_round(base, pairs, generation_steps, train_steps, 0)
    cost = forward_equivalents(pairs, generation_steps, train_steps, BATCH)
    report(name, student, generation_steps, cost)
    if name == "reference":
        second, _ = reflow_round(student, pairs, generation_steps, train_steps, 1)
        report("second round", second, generation_steps, 2 * cost)
path = labkit.write_run(LAB, "ablation", rows, {
    "question": "Which part of the reflow budget matters, and does reflow copy the solver error of its pairs?",
    "workload": {"configuration": "; ".join(f"{k}: {v}" for k, v in ARMS.items())},
    "aggregated_metrics": {"arms": {r["arm"]: r["sliced_w2"] for r in rows}},
    "known_limitations": ["one training seed: treat small differences as noise", "2-D toy"]})
print(f"wrote {len(rows)} rows to {path}")
