"""Lab B experiment: swap estimates, raw vs IPS ranking, clipping (SYNTHETIC).

    python experiments/run_swap.py
    LAB_IMPL=solution python experiments/run_swap.py
"""
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

import position as pos  # noqa: E402
from sim import Config, draw, world  # noqa: E402

rows, summary = [], {}
base = Config()


def estimate(cfg, n, seed, clip=np.inf):
    log = draw(cfg, n, np.random.default_rng(seed))
    ests = [pos.swap_ratio(log, k) for k in (2, 3)]
    ips = pos.ips_scores(log, (1.0, ests[0][0], ests[1][0]), clip)
    return log, ests, ips


# 1. ratios against the simulator, and flat examination
for name, cfg in (("position effect", base), ("flat", replace(base, exam=(0.6, 0.6, 0.6)))):
    for k in (2, 3):
        truth = cfg.exam[k - 1] / cfg.exam[0]
        out = [estimate(cfg, 20_000, s)[1][k - 2] for s in range(100)]
        summary[f"{name} p{k}/p1"] = {"truth": round(truth, 3), "mean": round(float(np.mean([o[0] for o in out])), 3),
                                      "coverage": float(np.mean([o[1] <= truth <= o[2] for o in out]))}

# 2. ranking agreement by sample size, ranker quality, swap fraction and trust bias
for name, kw in (("default", {}), ("good ranker", {"ranker_noise": 0.02}), ("swap 2%", {"swap_fraction": 0.02}),
                 ("trust bias", {"trust": (0.15, 0.05, 0.0)})):
    for n in (1_000, 5_000, 20_000, 100_000):
        cell = []
        for seed in range(40):
            cfg = replace(base, world_seed=seed, **kw)
            rel, _ = world(cfg)
            try:
                log, ests, ips = estimate(cfg, n, seed)
            except ValueError:
                continue
            naive = [log.clicks[:, k].mean() / log.clicks[:, 0].mean() for k in (1, 2)]
            cell.append({"cell": name, "n": n, "seed": seed,
                         "tau_raw": float(kendalltau(pos.raw_ctr(log), rel).statistic),
                         "tau_ips": float(kendalltau(ips, rel).statistic),
                         "p3_swap": ests[1][0], "p3_naive": float(naive[1])})
        rows += cell
        summary[f"{name} n={n}"] = {key: round(float(np.mean([r[key] for r in cell])), 3)
                                    for key in ("tau_raw", "tau_ips", "p3_swap", "p3_naive")}
        summary[f"{name} n={n}"]["usable_seeds"] = len(cell)

# 3. very low examination at rank 3: spread and bias against clipping (known ratios)
low = replace(base, exam=(0.9, 0.6, 0.018))
rel, score = world(low)
ratios = (1.0, low.exam[1] / low.exam[0], low.exam[2] / low.exam[0])
for clip in (np.inf, 20.0, 10.0, 3.0):
    scores = np.array([pos.ips_scores(draw(low, 5_000, np.random.default_rng(s)), ratios, clip) for s in range(200)])
    bias = scores.mean(0) - low.exam[0] * rel
    summary[f"p3/p1=0.02 clip={clip}"] = {"mean_abs_bias": round(float(np.abs(bias).mean()), 4),
                                          "mean_sd": round(float(scores.std(0).mean()), 4),
                                          "rmse": round(float(np.sqrt(((scores - low.exam[0] * rel) ** 2).mean())), 4)}

for k, v in summary.items():
    print(k, v)
path = labkit.write_run(LAB, "swap", rows, {
    "question": "Do swap-estimated propensities and IPS recover true draft quality?",
    "workload": {"configuration": "3 slots, 12 drafts, PBM with optional trust bias"},
    "aggregated_metrics": {"cells": summary},
    "known_limitations": ["synthetic selection model", "slots are selected independently"],
})
print(f"wrote {len(rows)} rows to {path}")
