"""Lab A experiment 1: your recursion against torch, and the feasibility bound.

    python experiments/run_loss_check.py
"""
import math
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from ctc import log_likelihood, min_frames  # noqa: E402

torch.set_num_threads(1)
rng = np.random.default_rng(0)


def library(lp, target, blank=0, zero=False):
    return float(torch.nn.functional.ctc_loss(torch.tensor(lp)[:, None], torch.tensor([target]), torch.tensor([len(lp)]),
                                              torch.tensor([len(target)]), blank=blank, reduction="none",
                                              zero_infinity=zero)[0])


rows = []
for i in range(400):
    u = int(rng.integers(1, 21))
    target = rng.integers(1, 5, u).tolist()                  # 4 labels: many repeats
    t = int(rng.integers(u, 2 * u + 4))
    x = rng.normal(size=(t, 5))
    lp = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
    mine, lib = -log_likelihood(lp, target), library(lp, target)
    rows.append({"T": t, "U": u, "need": min_frames(target), "mine": mine if math.isfinite(mine) else None,
                 "library": lib if math.isfinite(lib) else None, "zero_infinity": library(lp, target, zero=True)})
finite = [r for r in rows if r["library"] is not None]
short = [r for r in rows if r["T"] < r["need"]]
gap = max(abs(r["mine"] - r["library"]) / abs(r["library"]) for r in finite)
agree = all((r["T"] < r["need"]) == (r["library"] is None) == (r["mine"] is None) for r in rows)
missed = sum(r["T"] >= r["U"] for r in short)

# BREAK: blank index inside the target. The library does not object.
x = rng.normal(size=(12, 5))
lp = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
silent = library(lp, [1, 0, 2])
try:
    log_likelihood(lp, [1, 0, 2])
    yours = "accepted"
except ValueError as e:
    yours = f"ValueError: {e}"

agg = {"utterances": len(rows), "infeasible": len(short), "infeasible_but_T_at_least_U": missed,
       "bound_and_infinity_agree": agree, "max_relative_gap": gap,
       "losses_that_zero_infinity_reports_as_0": sum(r["zero_infinity"] == 0 for r in rows),
       "blank_in_target": {"library_loss": silent, "yours": yours}}
for k, v in agg.items():
    print(f"{k:42s} {v}")
print("wrote", labkit.write_run(LAB, "loss-check", rows, {
    "question": "Does the hand recursion match the library, and is T < U + r exactly the infinite set?",
    "workload": {"configuration": "400 random posteriors, 4 labels, U 1-20, seed 0"}, "aggregated_metrics": agg,
    "known_limitations": ["random posteriors, not a trained model"]}))
