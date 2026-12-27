"""Lab B experiment 2: brightness drift over many extension calls. Simulation.

    python experiments/run_extension.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from measure import (call_levels, drift_terms, extension_boundaries, frame_diff, growth_ratio,  # noqa: E402
                     predicted_drift, spike_ratio)
from pipeline import Job, generate, scene  # noqa: E402

FC, CALLS, SEEDS, FLICKER = 49, 25, 48, 0.004
rows, summary = [], {}
for path_name in ("none", "8bit", "low_contrast"):
    for fo in (1, 9, 17):
        for blend in (False, True):
            frames = FC + (CALLS - 1) * (FC - fo)
            _, background, mask = scene("passing", frames)
            seams = extension_boundaries(frames, FC, fo)
            levels, ratios = [], []
            for seed in range(SEEDS):
                video = generate(Job(frames=frames, fc=FC, fo=fo, path=path_name, blend=blend,
                                     flicker=FLICKER, seed=seed))
                levels.append(call_levels(video, background, mask, seams))
                ratios.append(spike_ratio(frame_diff(video, mask), seams))
            levels = np.array(levels)
            b, sigma = drift_terms(levels[:, :12])
            drift = levels - levels[:, :1]
            bias, spread = predicted_drift(CALLS, b, sigma)
            key = f"{path_name}, fo {fo}, blend {blend}"
            summary[key] = {
                "b_from_12_calls": b, "sigma_from_12_calls": sigma, "spike_ratio": float(np.mean(ratios)),
                "mean_drift_12_calls": float(drift[:, 11].mean()), "sd_drift_12_calls": float(drift[:, 11].std(ddof=1)),
                "mean_drift_25_calls": float(drift[:, 24].mean()), "sd_drift_25_calls": float(drift[:, 24].std(ddof=1)),
                "extrapolated_bias_25": bias, "extrapolated_sd_25": spread,
                "standard_error_of_mean_25": float(drift[:, 24].std(ddof=1) / SEEDS ** 0.5),
                "growth_ratio": growth_ratio(levels.mean(0))}
            rows += [{"path": path_name, "fo": fo, "blend": blend, "seed": s, "call": c, "level": float(v)}
                     for s, line in enumerate(levels) for c, v in enumerate(line)]
print(f"brightness x 1000, {SEEDS} seeds; b and sigma are fitted on the first 12 calls")
for key, s in summary.items():
    print(f"{key:32s} b {1e3 * s['b_from_12_calls']:6.2f}  sigma {1e3 * s['sigma_from_12_calls']:5.2f}  "
          f"25 calls: mean {1e3 * s['mean_drift_25_calls']:6.1f} (extrapolated {1e3 * s['extrapolated_bias_25']:6.1f}), "
          f"sd {1e3 * s['sd_drift_25_calls']:5.1f} ({1e3 * s['extrapolated_sd_25']:5.1f})  "
          f"growth {s['growth_ratio']:5.2f}  spike ratio {s['spike_ratio']:.2f}")
path = labkit.write_run(LAB, "extension", rows, {
    "question": "Is drift across extension boundaries linear, and does overlap or blending remove it?",
    "workload": {"configuration": f"fc {FC}, {CALLS} calls, flicker {FLICKER}, {SEEDS} seeds, no autoencoder"},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated denoiser whose only state is brightness",
                          "growth ratio is noise when the mean drift is near zero"]})
print(f"wrote {len(rows)} rows to {path}")
