"""Lab C experiment: selectors, poisoned-vote filtering, edit cost (SYNTHETIC).

    python experiments/run_datasets.py
    LAB_IMPL=solution python experiments/run_datasets.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

import feedback_data as fd  # noqa: E402
from bugged_split import split_train  # noqa: E402
from sim import SLICES, adjudicate, draw, draw_edits  # noqa: E402

rows, summary = [], {}

# 1. eval mining
exps, votes, _ = draw(20_000, seed=0)
for budget in (100, 300, 1000):
    items = fd.build_eval_set(exps, budget, adjudicate, "guide-v1", 28, np.random.default_rng(budget))
    prec = {k: [round(x, 3) for x in v] for k, v in fd.selector_precision(items).items()}
    by = {e.trace_id: e.slice for e in exps}
    slice_prec = {s: {name: round(float(np.mean([i.label for i in items
                                                 if i.selector == name and by[i.trace_id] == s])), 3)
                      for name in fd.SELECTORS} for s in SLICES}
    summary[f"eval budget={budget}"] = {
        "precision_lo_hi": prec, "precision_by_slice": slice_prec,
        "unweighted_defect_rate": round(float(np.mean([i.label for i in items])), 3),
        "reweighted_prevalence": round(fd.prevalence(items, exps), 3),
        "true_defect_rate": round(float(np.mean([e.defect for e in exps])), 3)}

# 2. training data under attack
FILTERS = {"none": (10**9, 0.0, 10**9), "caps+age+rate": (20, 1.5, 30), "tight caps": (2, 1.5, 3)}
for attack in ("none", "burst", "sleeper"):
    for fname, cfg in FILTERS.items():
        cell = []
        for seed in range(5):
            exps, votes, bad = draw(20_000, seed=seed, attack=attack)
            items = fd.build_eval_set(exps, 300, adjudicate, "guide-v1", 28, np.random.default_rng(seed))
            kept, manifest = fd.filter_votes(votes, *cfg)
            train, split = split_train(kept, items, snapshot_day=28)
            n_up = sum(v.value == "up" for v in train)
            lo, hi = fd.lambda_d_range(n_up, len(train) - n_up)
            kept_ids = {v.vote_id for v in kept}
            cell.append({"attack": attack, "filter": fname, "seed": seed, **manifest, **split,
                         "train_rows": len(train), "up": n_up, "lambda_d_lo": lo, "lambda_d_hi": hi,
                         "poisoned_fraction": sum(v.vote_id in bad for v in train) / len(train),
                         "poisoned_removed": 1 - len(bad & kept_ids) / len(bad) if bad else None,
                         "legit_lost": 1 - len(kept_ids - bad) / (len(votes) - len(bad))})
        rows += cell
        summary[f"{attack} / {fname}"] = {
            k: round(float(np.mean([r[k] for r in cell])), 3)
            for k in ("poisoned_fraction", "poisoned_removed", "legit_lost", "lambda_d_lo", "in_eval")
            if cell[0][k] is not None}

# 3. edit cost as a violation signal
for share in (0.0, 0.25, 0.5, 0.75, 1.0):
    edits = draw_edits(600, seed=1, added_share=share)
    cost = np.array([fd.edit_cost(a, b) for a, b, _ in edits])
    bad = np.array([v for *_, v in edits])
    auc = mannwhitneyu(cost[bad], cost[~bad]).statistic / (bad.sum() * (~bad).sum())
    summary[f"edit added_share={share}"] = {"auc_cost_predicts_violation": round(float(auc), 3)}

for k, v in summary.items():
    print(k, v)
path = labkit.write_run(LAB, "datasets", rows, {
    "question": "Which selectors find defects, what do vote filters stop, and when does edit cost mislead?",
    "workload": {"configuration": "20,000 exposures; attacks none/burst/sleeper; 5 seeds"},
    "aggregated_metrics": {"cells": summary},
    "known_limitations": ["synthetic users, attackers and edits", "one simulated rater pool"],
})
print(f"wrote {len(rows)} rows to {path}")
