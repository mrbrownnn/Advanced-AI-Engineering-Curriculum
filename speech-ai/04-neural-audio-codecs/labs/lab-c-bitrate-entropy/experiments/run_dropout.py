"""Lab C experiment 2: decode with fewer levels than encoded, with and without quantizer dropout.

    python experiments/run_dropout.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-vq-rvq-fsq")
import torch  # noqa: E402
from quantizers import rvq_decode  # noqa: E402
from rates import levels_for_batch  # noqa: E402
from synth import corpus  # noqa: E402
from toy_codec import Recipe, train  # noqa: E402

mel = {s: np.concatenate([u.mel for k in ("clean", "music") for u in corpus(k, 24, seed=s)]) for s in (1, 2)}
mean, std = mel[1].mean(0), mel[1].std()
x, y = (torch.tensor((mel[s] - mean) / std, dtype=torch.float32) for s in (1, 2))
rows, summary = [], {}
for name, p in (("p=0", 0.0), ("p=0.5", 0.5), ("p=1", 1.0)):
    curves, full = [], []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        recipe = Recipe(size=32, levels=8, lookup=16, seed=seed)
        drawn = []

        def sampler(n):
            drawn.append(levels_for_batch(n, recipe.levels, p, rng))
            return drawn[-1]

        codec, _ = train(recipe, x, sampler)
        codes = codec.codes(y)
        with torch.no_grad():
            curve = [float(((codec.decode(rvq_decode(codes, codec.books, q)) - y) ** 2).mean() ** 0.5) * std
                     for q in range(1, recipe.levels + 1)]
        full.append(float(np.mean(np.concatenate(drawn) == recipe.levels)))
        curves.append(curve)
        rows.append({"dropout": name, "seed": seed, "rmse_db_by_levels": curve, "share_at_full_rate": full[-1]})
    summary[name] = {"rmse_db_by_levels": np.mean(curves, 0).tolist(), "spread_over_seeds": np.ptp(curves, 0).tolist(),
                     "share_at_full_rate": float(np.mean(full))}
    print(f"{name:6s} trained at full rate {np.mean(full):.2f} of the time | RMSE dB with 1..8 levels "
          + " ".join(f"{v:.2f}" for v in np.mean(curves, 0)) + f" | largest seed spread {np.ptp(curves, 0).max():.2f}")
path = labkit.write_run(LAB, "dropout", rows, {
    "question": "What does decoding with fewer levels cost, and what does dropout cost at the full rate?",
    "workload": {"configuration": "toy autoencoder, 8 levels of 32, 300 steps, 3 seeds"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy autoencoder over log-mel frames", "three seeds; compare differences with spread_over_seeds"]})
print(f"wrote {len(rows)} rows to {path}")
