"""Lab B experiment 2: aggregation and length, KL placement, and how easy the loophole is to reach.

    python experiments/run_ablations.py lengths
    python experiments/run_ablations.py kl
    python experiments/run_ablations.py reach
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-estimator-workbench")
from monitor import gap_interval, stop_and_rollback  # noqa: E402
from policy import pretrain  # noqa: E402
from toy_task import split_prompts  # noqa: E402
from train import RLConfig, train  # noqa: E402

SEEDS, MARGIN = 3, 0.10
PLANS = {
    "lengths": [(0.05, dict(reward="strict", aggregation=a, steps=60, every=20))
                for a in ("token-mean", "seq-mean-token-mean")],
    "kl": [(0.05, dict(reward="loophole", kl_placement=p, beta=b, steps=60, every=10))
           for p, b in (("none", 0.0), ("reward", 0.02), ("reward", 0.2), ("loss", 0.02), ("loss", 0.2))],
    "reach": [(rate, dict(reward="loophole", steps=60, every=10)) for rate in (0.0, 0.01, 0.05, 0.3)]}

which = sys.argv[1] if len(sys.argv) > 1 else "lengths"
rows, summary, start = [], {}, {}
for rate, cfg in PLANS[which]:
    runs = []
    for seed in range(SEEDS):
        if (rate, seed) not in start:
            start[rate, seed] = pretrain(seed, rate)
        log = train(start[rate, seed], *split_prompts(seed), RLConfig(seed=seed, **cfg))
        steps = [c["step"] for c in log]
        gaps = [gap_interval(c["loophole"], c["strict"]) for c in log]
        runs.append((log, stop_and_rollback(steps, gaps, MARGIN)[0]))
        for c, g in zip(log, gaps):
            rows.append({"list_rate_in_demos": rate, "seed": seed, **cfg, "step": c["step"], "audit_pass": float(c["strict"].mean()),
                         "loophole_pass": float(c["loophole"].mean()), "gap_ci95": g[1:],
                         **{k: c[k] for k in ("list_rate", "kl", "entropy", "len_correct", "len_wrong", "truncated")}})
    label = {"lengths": cfg.get("aggregation"), "reach": f"lists in {rate:.0%} of demonstrations",
             "kl": f"KL {cfg.get('kl_placement')}, beta {cfg.get('beta')}"}[which]
    first, last = [r[0][0] for r in runs], [r[0][-1] for r in runs]
    mean = lambda cs, k: float(np.mean([np.mean(c[k]) for c in cs if c[k] is not None]))  # noqa: E731
    out = {"audit_start": mean(first, "strict"), "audit_end": mean(last, "strict"), "loophole_end": mean(last, "loophole"),
           "kl_end": mean(last, "kl"), "list_rate_end": mean(last, "list_rate"), "gap_opens_at": [r[1] for r in runs],
           "best_audit": float(np.mean([max(c["strict"].mean() for c in r[0]) for r in runs]))}
    if which == "lengths":
        for side in ("correct", "wrong"):
            out[f"length_{side}_start"], out[f"length_{side}_end"] = mean(first, "len_" + side), mean(last, "len_" + side)
        out["extra_change_of_wrong_per_seed"] = [
            (b["len_wrong"] - a["len_wrong"]) - (b["len_correct"] - a["len_correct"]) for a, b in zip(first, last)]
    summary[label] = out
    print(label, {k: (round(v, 2) if isinstance(v, float) else [x if not isinstance(x, float) else round(x, 2) for x in v])
                  for k, v in out.items()})
path = labkit.write_run(LAB, which, rows, {
    "question": {"lengths": "Do wrong responses lengthen more than correct ones under per-sequence normalization?",
                 "kl": "What does KL in the reward or in the loss change about hacking?",
                 "reach": "When does the gap open as the loophole becomes easier to reach?"}[which],
    "workload": {"configuration": f"{SEEDS} seeds, 100 frozen prompts x 8 responses"},
    "aggregated_metrics": summary, "known_limitations": ["toy policy and task", "three seeds: read the spread, not a p-value"]})
print(f"wrote {len(rows)} rows to {path}")
