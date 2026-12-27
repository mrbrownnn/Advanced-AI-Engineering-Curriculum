"""Lab A experiment 2: does an autoregressive decoder ignore z, and does annealing help?

    python experiments/run_collapse.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from trainer import evaluate, train  # noqa: E402

STEPS, LATENT, SEEDS = 2000, 16, (0, 1, 2)
# name: decoder, beta, warm-up steps
ARMS = {"mlp, beta 1": ("mlp", 1.0, 0),
        "autoregressive, beta 0.25": ("autoregressive", 0.25, 0),
        "autoregressive, beta 1": ("autoregressive", 1.0, 0),
        "autoregressive, beta 1, annealed": ("autoregressive", 1.0, STEPS // 2),
        "autoregressive, beta 4": ("autoregressive", 4.0, 0)}

rows, summary = [], {}
print(f"{'arm':34s} seed   ELBO   recon   rate  below 0.01  prob change  resample cost (nats)")
for arm, (decoder, beta, warmup) in ARMS.items():
    for seed in SEEDS:
        enc, dec, history = train(decoder, beta, LATENT, warmup, seed, STEPS)
        r = {"arm": arm, "seed": seed, **evaluate(enc, dec), "history": history}
        rows.append(r)
        print(f"{arm:34s} {seed:4}  {r['elbo']:6.2f}  {r['nll']:6.2f} {r['rate']:6.2f}  {LATENT - r['active']:4}/{LATENT}"
              f"      {r['resample_change']:.3f}        {r['resample_cost']:6.2f}")
    mine = [r for r in rows if r["arm"] == arm]
    summary[arm] = {k: sum(r[k] for r in mine) / len(mine)
                    for k in ("elbo", "nll", "rate", "active", "resample_change", "resample_cost")}

path = labkit.write_run(LAB, "collapse", rows, {
    "question": "Is z ignored, judged by per-dimension KL and by resampling z?",
    "workload": {"configuration": f"synthetic 8x8 strokes, latent {LATENT}, {STEPS} steps, 2048 held-out images"},
    "aggregated_metrics": summary,
    "confidence": {"method": "3 training seeds per arm, listed in raw.jsonl; no interval",
                   "confidence_level": None, "intervals": {}},
    "known_limitations": ["synthetic strokes, not MNIST", "the resample test feeds the true earlier pixels to the decoder",
                          "one latent size and one annealing schedule"]})
print(f"wrote {len(rows)} rows to {path}")
