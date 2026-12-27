"""Lab C experiment 1: distortion by level count, and nominal, entropy, adaptive and token rates.

The codec is an RVQ fitted with k-means to log-mel frames at 100 Hz. Two codecs: one fitted
to all three content types, one fitted to clean speech only.

    python experiments/run_frontier.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-vq-rvq-fsq")
import torch  # noqa: E402
from fit import fit_rvq  # noqa: E402
from quantizers import rvq_decode, rvq_encode  # noqa: E402
from rates import plugin_entropy, rate_report, saturation_level, uniform_reference  # noqa: E402
from synth import corpus  # noqa: E402

KINDS, SIZE, LEVELS, FRAME_RATE = ("clean", "noisy", "music"), 256, 8, 100.0
TOLERANCE_DB, TOLERANCE_SHARE = 0.5, 0.2   # two definitions of "saturated": absolute, and relative to the final RMSE
tensor = lambda utts: torch.tensor(np.concatenate([u.mel for u in utts]), dtype=torch.float32)
train = {k: corpus(k, 24, seed=1) for k in KINDS}
test = {k: corpus(k, 24, seed=2) for k in KINDS}
centre = torch.cat([tensor(train[k]) for k in KINDS]).mean(0)
CODECS = {"mixed": KINDS, "clean only": ("clean",)}

rows, summary, bias = [], {}, {}
rng = np.random.default_rng(0)
for codec, kinds in CODECS.items():
    books = fit_rvq(torch.cat([tensor(train[k]) for k in kinds]) - centre, SIZE, LEVELS)
    for kind in KINDS:
        curves, streams = [], []
        for u in test[kind]:
            x = torch.tensor(u.mel, dtype=torch.float32) - centre
            codes = rvq_encode(x, books)
            curve = [float(((rvq_decode(codes, books, q) - x) ** 2).mean().sqrt()) for q in range(1, LEVELS + 1)]
            curves.append(curve)
            streams.append(codes.numpy())
            rows.append({"codec": codec, "content": kind, "utterance": u.uid, "rmse_db_by_levels": curve,
                         "saturation_level": saturation_level(np.array(curve), TOLERANCE_DB),
                         "saturation_level_relative": saturation_level(np.array(curve), TOLERANCE_SHARE * curve[-1]),
                         **rate_report(codes.numpy(), SIZE, FRAME_RATE)})
        codes = np.concatenate(streams)
        mine = [r for r in rows if (r["codec"], r["content"]) == (codec, kind)]
        report = rate_report(codes, SIZE, FRAME_RATE)
        entropy = [plugin_entropy(codes[:, q]) for q in range(LEVELS)]
        quartiles = {key: np.percentile([r[key] for r in mine], [25, 50, 75]).tolist()
                     for key in ("saturation_level", "saturation_level_relative")}
        summary[f"{codec} / {kind}"] = {
            "rmse_db_by_levels": np.mean(curves, 0).tolist(), "entropy_bits_by_level": entropy,
            "saturation_quartiles": quartiles, "pooled_rates": report,
            "adaptive_bps_per_utterance": float(np.mean([r["adaptive_bps"] for r in mine]))}
        f = lambda v, d=2: " ".join(f"{a:.{d}f}" for a in v)
        print(f"{codec:10s} / {kind:5s} RMSE dB {f(np.mean(curves, 0))} | "
              f"saturates at {quartiles['saturation_level']} (0.5 dB), {quartiles['saturation_level_relative']} (20%)")
        print(f"{'':19s}entropy bits {f(entropy)} of {np.log2(SIZE):.0f} | nominal {report['nominal_bps']:.0f}, entropy "
              f"{report['entropy_bps']:.0f}, adaptive {report['adaptive_bps']:.0f} bps pooled, "
              f"{summary[f'{codec} / {kind}']['adaptive_bps_per_utterance']:.0f} per utterance | {report['tokens_per_s']:.0f} tokens/s")
        if codec == "mixed" and kind == "clean":
            for n in (200, 1000, len(codes)):
                bias[n] = {"level_1": plugin_entropy(codes[:n, 0]), "level_8": plugin_entropy(codes[:n, 7]),
                           "uniform_reference": uniform_reference(n, SIZE, rng)}
for n, b in bias.items():
    print(f"{n:5d} frames: level 1 {b['level_1']:.2f} bits, level 8 {b['level_8']:.2f} bits, "
          f"a perfectly used codebook would show {b['uniform_reference']:.2f}")
path = labkit.write_run(LAB, "frontier", rows, {
    "question": "Where does distortion saturate per content type, and how far is each level's entropy below log2 K?",
    "workload": {"configuration": f"K={SIZE}, Q={LEVELS}, 100 frames/s, 24 utterances of 2 s per content type"},
    "aggregated_metrics": {"cells": summary, "sample_size_effect": {str(k): v for k, v in bias.items()}},
    "known_limitations": ["toy RVQ over log-mel frames, not a neural codec", "order-0 entropy: no context between frames or levels",
                          "distortion is log-mel RMSE; nobody listened"]})
print(f"wrote {len(rows)} rows to {path}")
