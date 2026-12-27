"""Lab B experiment 2: spacing, eta and pairing with a perfect denoiser.

The denoiser is exact, so every distance above the noise floor comes from the sampler.

    python experiments/run_spacing.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-toy-diffusion")
from common import POINTS, run_cell  # noqa: E402
from schedules import alpha_bar, cosine_betas, linear_betas  # noqa: E402
from toy import DATA, exact_predictor  # noqa: E402

COUNTS, SEEDS = (50, 20, 10, 5, 2), range(8)
rows, summary = [], {}
for schedule, make in (("linear", linear_betas), ("cosine", cosine_betas)):
    abar = alpha_bar(make())
    predict = exact_predictor(DATA, abar)
    for eta in (0.0, 1.0):
        for spacing in ("trailing", "leading", "linspace"):
            for n in COUNTS:
                c = run_cell(predict, "epsilon", abar, n, eta, spacing, SEEDS)
                first = c["first_timesteps"][0]
                rows.append({"schedule": schedule, "abar_at_first_step": float(abar[first]), **c})
                cell = f"{schedule} / eta {eta} / {spacing} / {n}"
                summary[cell] = {"distance": float(np.mean(c["distance"])), "sd": float(np.std(c["distance"], ddof=1)),
                                 "spread": float(np.mean(c["spread"]))}
                print(f"{cell:36s} starts at {first} (signal amplitude {abar[first] ** 0.5:.3f})  distance "
                      f"{np.mean(c['distance']):.4f} +- {np.std(c['distance'], ddof=1):.4f}  spread {np.mean(c['spread']):.3f}", flush=True)

# Pairing: the same comparison (20 against 50 steps) with shared and with separate starting noise.
abar = alpha_bar(linear_betas())
predict, many = exact_predictor(DATA, abar), range(24)
a = np.array(run_cell(predict, "epsilon", abar, 20, 0.0, "trailing", many)["distance"])
b = np.array(run_cell(predict, "epsilon", abar, 50, 0.0, "trailing", many)["distance"])
other = np.array(run_cell(predict, "epsilon", abar, 50, 0.0, "trailing", many,
                          start=lambda s: np.random.default_rng((77, s)).standard_normal((POINTS, 2)))["distance"])
summary["pairing"] = {"mean_difference": float((a - b).mean()), "sd_paired": float((a - b).std(ddof=1)),
                      "sd_separate_noise": float((a - other).std(ddof=1))}
print("20 against 50 steps, 24 seeds:", {k: round(v, 5) for k, v in summary["pairing"].items()})
path = labkit.write_run(LAB, "spacing", rows, {
    "question": "How much error do spacing and eta add when the denoiser itself is perfect?",
    "workload": {"configuration": f"exact mixture denoiser, {POINTS} samples per seed"},
    "aggregated_metrics": summary,
    "confidence": {"method": "sd over 8 seeds (24 for pairing)", "confidence_level": None, "intervals": {}},
    "known_limitations": ["2-D toy data; the exact denoiser has no training error"]})
print(f"wrote {len(rows)} rows to {path}")
