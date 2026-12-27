"""Lab A experiment 2: free bits and KL weights.

    python experiments/run_collapse.py [--seeds 1] [--updates 300] [--beta-dyn 1.0]
"""
import argparse

from common import LAB, Config, labkit, mean_over_seeds, measure, show

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--updates", type=int, default=300)
ap.add_argument("--beta-dyn", type=float, default=1.0)
args = ap.parse_args()

VARIANTS = {"free bits, rep 0.1": {}, "no free bits, rep 0.1": {"free_nats": 0.0},
            "free bits, rep 1": {"beta_rep": 1.0}, "no free bits, rep 1": {"free_nats": 0.0, "beta_rep": 1.0}}
rows, table = [], {}
for name, change in VARIANTS.items():
    runs = []
    for seed in range(args.seeds):
        metrics, log = measure(Config(beta_dyn=args.beta_dyn, **change), seed, args.updates)
        runs.append(metrics)
        rows.append({"variant": name, "seed": seed, **metrics, "log": log})
    m = table[name] = mean_over_seeds(runs)
    print(f"\n{name} (dyn weight {args.beta_dyn:g}, mean of {args.seeds} seed(s))")
    print(f"  KL {m['kl_nats_per_step']:.2f} nats per step   training {m['train_seconds']:.1f} s")
    print(f"  probe R^2                    {show(m['probe_r2'])}")
    print(f"  position error by horizon    {show(m['position_error'])}", flush=True)
path = labkit.write_run(LAB, "collapse", rows, {
    "question": "Do free bits alone decide whether the posterior collapses?",
    "workload": {"configuration": f"synthetic world, {args.updates} updates, dyn weight {args.beta_dyn:g}, seeds 0..{args.seeds - 1}"},
    "aggregated_metrics": table,
    "confidence": {"method": "none; every seed is in raw.jsonl", "confidence_level": None, "intervals": {}},
    "known_limitations": ["tiny model and 11-number frames", "few seeds", "short training"]})
print(f"\nwrote {len(rows)} rows to {path}")
