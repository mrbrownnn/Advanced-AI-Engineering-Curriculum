"""Lab D: five fine-tuning policies at two label budgets, plus the missing mask vector.

    python experiments/run_policies.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from finetune import Policy, load_problems, paired_bootstrap, tensor_report  # noqa: E402
from toy_ctc import dataset, finetune, load_for_finetuning, score  # noqa: E402
from toyssl import World  # noqa: E402

torch.set_num_threads(1)
SEEDS, BUDGETS = (0, 1, 2), (8, 48)
POLICIES = [Policy("standard"), Policy("no head-only phase", head_only_steps=0), Policy("top-2 re-initialized", reinit_top=2),
            Policy("mask_time_prob 0.65", mask_time_prob=0.65), Policy("BREAK front unfrozen", freeze_front=False)]
world, rng = World(), np.random.default_rng(0)
test_x, test_y = dataset(world, 100, 999)
lengths = [len(t) for t in test_y]
rows, summary, edits = [], {}, {}

for budget in BUDGETS:
    print(f"\n{budget} labelled utterances: token error rate\npolicy                  "
          + "".join(f" seed {s}" for s in SEEDS) + "    mean  minus standard, 95% over test utterances   masked  sec")
    for policy in POLICIES:
        runs = []
        for s in SEEDS:
            x, y = dataset(world, budget, 100 + s)
            encoder, _ = load_for_finetuning("toy-cluster")
            run = finetune(encoder, policy, x, y, s)
            e = edits[policy.name, budget, s] = score(encoder, run.pop("head"), test_x, test_y)
            runs.append({**run, "error": sum(e) / sum(lengths)})
            rows.append({"policy": policy.name, "budget": budget, "seed": s, "edits": e, **runs[-1]})
        # The unit is the test utterance: edits are averaged over seeds first.
        mean_edits = [np.mean([edits[p, budget, s] for s in SEEDS], axis=0) for p in (policy.name, "standard")]
        gap = paired_bootstrap(*mean_edits, lengths, rng)
        by_seed = [r["error"] - q["error"] for r, q in zip(runs, [r for r in rows if r["policy"] == "standard" and r["budget"] == budget])]
        summary[f"{policy.name}/{budget}"] = {"error": [r["error"] for r in runs], "minus_standard": list(gap), "by_seed": by_seed}
        print(f"{policy.name:24s}" + "".join(f"{r['error']:7.3f}" for r in runs) + f"{np.mean([r['error'] for r in runs]):8.3f}"
              f"  {gap[0]:+.3f} [{gap[1]:+.3f}, {gap[2]:+.3f}] seeds " + " ".join(f"{d:+.3f}" for d in by_seed)
              + f" {np.mean([r['masked'] for r in runs]):7.2f} {np.mean([r['seconds'] for r in runs]):4.1f}")

print("\ncheckpoint without masked_spec_embed (loading behaviour is simulated)")
x, y = dataset(world, 8, 100)
for fixed in (False, True):
    for prob in (0.0, 0.05):
        encoder, missing = load_for_finetuning("toy-cluster", has_mask_vector=False, fixed_library=fixed)
        report, stop = tensor_report(encoder.masked_spec_embed.detach()), load_problems(missing, encoder.state_dict())
        run = finetune(encoder, Policy("load check", mask_time_prob=prob), x, y, 0, steps=40)
        rows.append({"policy": "missing mask vector", "fixed_library": fixed, "mask_time_prob": prob, "report": report,
                     "problems": stop, "failed_at": run["failed_at"], "loss": None if run["failed_at"] is not None else run["loss"]})
        print(f"fixed library {str(fixed):5s} mask_time_prob {prob:.2f}: min {report['min']:.2g}, max {report['max']:.2g}, NaN {report['nan']}; stop on {stop}; "
              + (f"loss not finite at step {run['failed_at']}" if run["failed_at"] is not None else f"last loss {run['loss']:.2f}"))

path = labkit.write_run(LAB, "policies", rows, {
    "question": "Which fine-tuning policy has the lowest error at a small and at a larger label budget?",
    "workload": {"budgets_utterances": list(BUDGETS), "seeds": len(SEEDS), "test_utterances": len(test_y)},
    "aggregated_metrics": summary,
    "confidence": {"method": "paired bootstrap over test utterances, edits averaged over seeds", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["toy encoder and synthetic language", "one hyperparameter setting, not tuned per policy",
                          "the bootstrap does not cover the choice of label subset; read the seeds for that"]})
print(f"\nwrote {len(rows)} rows to {path}")
