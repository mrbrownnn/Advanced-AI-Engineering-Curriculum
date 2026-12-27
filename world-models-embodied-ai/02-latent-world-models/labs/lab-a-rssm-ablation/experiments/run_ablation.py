"""Lab A experiment 1: remove one state path at a time.

    python experiments/run_ablation.py [--seeds 1] [--updates 400]
"""
import argparse

from common import LAB, Config, labkit, mean_over_seeds, measure, show

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--updates", type=int, default=400)
args = ap.parse_args()

VARIANTS = {"full": {}, "no deterministic path": {"deterministic": False}, "no stochastic path": {"stochastic": False}}
rows, table = [], {}
for name, change in VARIANTS.items():
    runs = []
    for seed in range(args.seeds):
        metrics, log = measure(Config(**change), seed, args.updates)
        runs.append(metrics)
        rows.append({"variant": name, "seed": seed, **metrics, "log": log})
    m = table[name] = mean_over_seeds(runs)
    print(f"\n{name} (mean of {args.seeds} seed(s))")
    print(f"  position error by horizon    {show(m['position_error'])}")
    print(f"  same, bugged_openloop.py     {show(m['rolling_error'])}")
    print(f"  recall accuracy by cue lag   {show(m['recall_accuracy'])}")
    print(f"  object after a drop          energy score {m['drop_energy_score']:.3f}   squared error: one sample "
          f"{m['drop_mse_one_sample']:.3f}, mean of 8 {m['drop_mse_mean_of_8']:.3f}")
    print(f"  KL {m['kl_nats_per_step']:.2f} nats per step   training {m['train_seconds']:.1f} s", flush=True)
path = labkit.write_run(LAB, "ablation", rows, {
    "question": "Which test case does each state path of the RSSM serve?",
    "workload": {"configuration": f"synthetic world, {args.updates} updates, seeds 0..{args.seeds - 1}"},
    "aggregated_metrics": table,
    "confidence": {"method": "none; every seed is in raw.jsonl", "confidence_level": None, "intervals": {}},
    "known_limitations": ["tiny model and 11-number frames", "few seeds"]})
print(f"\nwrote {len(rows)} rows to {path}")
