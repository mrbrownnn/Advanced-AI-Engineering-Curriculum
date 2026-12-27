"""Lab B: masked fraction, loss values at random initialization, codebook collapse, BEST-RQ usage.

    python experiments/run_calibration.py
"""
import math
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from masking import expected_fraction, sample_mask, span_lengths, to_mask_prob  # noqa: E402
from objectives import (bestrq_labels, cluster_loss, code_usage, contrastive_loss,  # noqa: E402
                        sample_negatives)
from toy_quantizer import train  # noqa: E402

torch.set_num_threads(1)
rows, summary = [], {}

print("masking (200 utterances per row)\nsetting                      T  formula   mean  sd of one utterance  mean span")
rng = np.random.default_rng(0)
settings = [("wav2vec 2.0 p=0.065 M=10", to_mask_prob(0.065, 10), 10), ("HuBERT p=0.08 M=10", to_mask_prob(0.08, 10), 10),
            ("BREAK mask_prob=0.065", 0.065, 10), ("fine-tuning 0.05", 0.05, 10), ("p=0.065 M=5", to_mask_prob(0.065, 5), 5)]
for name, mask_prob, M in settings:
    for T in (25, 100, 500, 1500):
        masks = [sample_mask(rng, T, mask_prob, M) for _ in range(200)]
        share = np.array([m.mean() for m in masks])
        spans = [s for m in masks for s in span_lengths(m)]
        row = {"part": "mask", "setting": name, "T": T, "formula": expected_fraction(mask_prob / M, M),
               "mean": float(share.mean()), "sd": float(share.std()), "mean_span": float(np.mean(spans or [0]))}
        rows.append(row)
        print(f"{name:26s} {T:5d} {row['formula']:8.3f} {row['mean']:6.3f} {row['sd']:12.3f} {row['mean_span']:16.1f}")
long = [r for r in rows if r["T"] >= 500]
summary["max_mean_error_T_ge_500"] = max(abs(r["mean"] - r["formula"]) for r in long)

print("\nlosses for independent random vectors, 2000 masked steps\nloss          classes  kappa    d   chance   loss   error")
g = torch.Generator().manual_seed(1)
n = 2000
for d in (16, 64, 256, 768):
    c, q = torch.randn(n, d, generator=g), torch.randn(n, d, generator=g)
    cells = [("contrastive", K + 1, k, contrastive_loss(c, q, sample_negatives(n, K, g), k))
             for K, k in ((100, 0.1), (100, 1.0), (20, 0.1))]
    cells += [("cluster", C, 0.1, cluster_loss(c, torch.randn(C, d, generator=g),
                                               torch.randint(0, C, (n,), generator=g))) for C in (100, 500)]
    for name, classes, kappa, value in cells:
        chance = math.log(classes)
        rows.append({"part": "init", "loss": name, "classes": classes, "kappa": kappa, "d": d,
                     "chance": chance, "value": float(value), "relative_error": float(value) / chance - 1})
        print(f"{name:12s} {classes:8d} {kappa:6.1f} {d:4d} {chance:8.3f} {float(value):6.3f} {float(value) / chance - 1:+7.1%}")

print("\njoint quantizer, toy training (perplexity: maximum 32, collapse 2)\nweight seed  first -> last contrastive   first -> last perplexity")
for weight in (0.0, 0.1, 1.0):
    ends = []
    for seed in (0, 1, 2):
        log = train(weight, seed)
        rows += [{"part": "diversity", "weight": weight, "seed": seed, **r} for r in log]
        ends.append(log[-1]["perplexity"])
        print(f"{weight:6.1f} {seed:4d} {log[0]['contrastive']:10.2f} -> {log[-1]['contrastive']:.2f}"
              f" {log[0]['perplexity']:20.1f} -> {log[-1]['perplexity']:.1f}")
    summary[f"final_perplexity_weight_{weight}"] = float(np.mean(ends))

print("\nBEST-RQ, 4000 frames, 320 inputs, 512 codes of size 16\noffset  normalize  codes used  perplexity")
g = torch.Generator().manual_seed(2)
A, book = torch.nn.init.xavier_uniform_(torch.empty(16, 320), generator=g), torch.randn(512, 16, generator=g)
frames = torch.randn(4000, 320, generator=g) * torch.linspace(0.2, 3, 320)
for offset in (0.0, 1.0, 5.0, 20.0):
    for normalize in (True, False):
        used, perp = code_usage(bestrq_labels(frames + offset, A, book, normalize), 512)
        rows.append({"part": "bestrq", "offset": offset, "normalize": normalize, "used": used, "perplexity": perp})
        print(f"{offset:6.1f} {str(normalize):>10s} {used:11d} {perp:11.1f}")
        summary[f"codes_offset_{offset:g}_{'norm' if normalize else 'raw'}"] = used

path = labkit.write_run(LAB, "calibration", rows, {
    "question": "Do masks and losses take the values that Lessons 3.3 to 3.5 predict, and what do the breaks look like?",
    "workload": {"utterances_per_mask_cell": 200, "masked_steps": n, "diversity_seeds": 3},
    "aggregated_metrics": summary,
    "known_limitations": ["random vectors and a toy quantizer; real networks at initialization have correlated outputs"]})
print(f"\nwrote {len(rows)} rows to {path}")
