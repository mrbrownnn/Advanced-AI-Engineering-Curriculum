"""Replicated optimizer runs: validation-confirmation gap, toy prediction, reuse."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import holdout  # noqa: E402
import optimizer  # noqa: E402
import toy  # noqa: E402
from world import CONFIRM_IDS, VAL_IDS, PromptWorld  # noqa: E402

REPS = 150


def cell(name, k=30, m=400, spread=0.0, adaptive=False, metric="valid", population="same",
         shared=0.3):
    gaps, diffs, true_gain = [], [], []
    for rep in range(REPS):
        world = PromptWorld(seed=rep, spread=spread, shared=shared)
        val = VAL_IDS[:m]
        r = optimizer.run_search(world, val, k, np.random.default_rng(rep), metric=metric,
                                 adaptive=adaptive)
        c = holdout.Holdout(CONFIRM_IDS[:600], val).confirm(
            world, r["best"], world.carried, population=population)
        gaps.append(r["best_score"] - c["score"])
        diffs.append(c["diff"])
        true_gain.append(r["best"].quality - world.carried.quality)
    row = {"cell": name, "k": k, "m": m, "spread": spread, "adaptive": adaptive,
           "metric": metric, "population": population, "shared": shared,
           "mean_gap": float(np.mean(gaps)), "gap_se": float(np.std(gaps, ddof=1) / REPS ** 0.5),
           "toy_prediction": toy.toy_bias(0.75, m, k),
           "mean_confirm_diff_vs_carried": float(np.mean(diffs)),
           "carry_over_better_rate": float(np.mean([d < 0 for d in diffs])),
           "mean_true_gain": float(np.mean(true_gain))}
    print(f"{name:14s} gap={row['mean_gap']:+.4f} toy={row['toy_prediction']:.4f} "
          f"diff={row['mean_confirm_diff_vs_carried']:+.4f} carry_wins={row['carry_over_better_rate']:.2f}")
    return row


def reuse(rounds=8):
    """Keep the confirmation sample and use it to pick among rounds."""
    reused, fresh = [], []
    for rep in range(REPS):
        world = PromptWorld(seed=rep)
        h = holdout.Holdout(CONFIRM_IDS[:600], VAL_IDS[:400], max_looks=rounds)
        rng = np.random.default_rng(rep)
        picks = []
        for _ in range(rounds):
            best = optimizer.run_search(world, VAL_IDS[:400], 5, rng)["best"]
            picks.append((h.confirm(world, best, world.carried)["score"], best.id, best))
        top_score, _, top = max(picks, key=lambda p: p[:2])
        new_sample = holdout.Holdout(CONFIRM_IDS[600:1200], VAL_IDS[:400])
        reused.append(top_score - top.quality)
        fresh.append(new_sample.confirm(world, top, world.carried)["score"] - top.quality)
    row = {"cell": "holdout_reuse", "rounds": rounds,
           "optimism_on_reused_sample": float(np.mean(reused)),
           "optimism_on_fresh_sample": float(np.mean(fresh))}
    print(row)
    return row


def main():
    rows = []
    for k in (5, 30):
        for m in (100, 400):
            rows.append(cell(f"equal_k{k}_m{m}", k=k, m=m))
    for shared in (0.0, 0.8):
        rows.append(cell(f"shared_{shared}", shared=shared))
    rows.append(cell("unequal", spread=0.03))
    rows.append(cell("unequal_adapt", spread=0.03, adaptive=True))
    rows.append(cell("shifted", spread=0.03, population="shifted"))
    rows.append(cell("gamed_metric", spread=0.03, metric="keyword"))
    rows.append(reuse())
    ledger = optimizer.call_ledger(40, 35, 5, 300, 3)
    rows.append({"cell": "call_ledger", **ledger})
    out = labkit.write_run(LAB, "optimizer", rows, {
        "question": "How large is the validation-confirmation gap, and where does the toy fail?",
        "workload": {"replications": REPS, "synthetic": True, "confirm_items": 600},
        "known_limitations": ["synthetic prompt world; not DSPy and not a language model"],
    })
    print("wrote", out)


if __name__ == "__main__":
    main()
