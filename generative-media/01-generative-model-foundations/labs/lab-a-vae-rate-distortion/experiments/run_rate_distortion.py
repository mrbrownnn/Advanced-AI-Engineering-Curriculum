"""Lab A experiment 1: rate against reconstruction for the MLP decoder.

    python experiments/run_rate_distortion.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from strokes import show  # noqa: E402
from trainer import evaluate, sample, train  # noqa: E402
from vae import bits_per_dim  # noqa: E402

BETAS, SEEDS = (0.25, 1.0, 4.0), (0, 1, 2)
CELLS = [(beta, 16, seed) for beta in BETAS for seed in SEEDS] + [(1.0, latent, 0) for latent in (2, 4, 32)]

rows, grids = [], {}
print("beta latent seed   ELBO  bpd<=   recon   rate  active")
for beta, latent, seed in CELLS:
    enc, dec, _ = train("mlp", beta, latent, seed=seed)
    r = {"beta": beta, "seed": seed, **evaluate(enc, dec)}
    r["bpd_bound"] = bits_per_dim(-r["elbo"], 64)
    rows.append(r)
    print(f"{beta:4} {latent:5} {seed:4}  {r['elbo']:6.2f}  {r['bpd_bound']:.3f}  {r['nll']:6.2f} {r['rate']:6.2f} "
          f"{r['active']:4}/{latent}")
    if seed == 0 and latent == 16:
        grids[f"beta={beta}"] = show(sample(dec, latent))

for name, grid in grids.items():
    print(f"\nprior samples, {name}, fixed noise\n{grid}")
means = {str(b): {k: sum(r[k] for r in rows if r["beta"] == b and r["latent"] == 16) / len(SEEDS)
                  for k in ("elbo", "nll", "rate", "active")} for b in BETAS}
path = labkit.write_run(LAB, "rate-distortion", rows, {
    "question": "How do rate and reconstruction move with beta and latent size?",
    "workload": {"configuration": "synthetic 8x8 strokes, MLP decoder, 2000 steps, 2048 held-out images"},
    "aggregated_metrics": {"mean_over_seeds_latent_16": means, "sample_grids": grids},
    "confidence": {"method": "3 training seeds per beta, listed in raw.jsonl; no interval",
                   "confidence_level": None, "intervals": {}},
    "known_limitations": ["synthetic strokes, not MNIST", "latent-size arm has one seed",
                          "bpd_bound comes from the ELBO, so it is an upper bound on the true value"]})
print(f"wrote {len(rows)} rows to {path}")
