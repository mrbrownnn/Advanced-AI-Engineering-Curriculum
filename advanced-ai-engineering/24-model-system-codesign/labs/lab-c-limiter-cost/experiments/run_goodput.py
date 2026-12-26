"""Lab C experiment 2: SLO-goodput of the mixed service, what limits it, and what it costs. SIMULATED.

    python experiments/run_goodput.py
"""
from collections import Counter
from dataclasses import replace

import numpy as np

import sweep as S
from economics import cost_per_million, replicas
from goodput import interval
from sweep import W, labkit

SEEDS, TARGET = range(6), 30.0
rows, summary = [], {}
CANDIDATES = {"mha": W.MHA, "gqa": W.GQA, "gqa, 12 TB/s": replace(W.GQA, hbm_bytes_per_s=12e12), "moe": W.MOE}
RELAX = {"KV memory x1.5": lambda c: (replace(c, usable_gib_per_gpu=(c.weight_bytes + 1.5 * c.kv_pool_bytes) / W.GIB / c.gpus), {}),
         "scheduler cap x2": lambda c: (c, {"cap": 2 * W.SCHEDULER_CAP}),
         "prefill budget x2": lambda c: (c, {"budget": 1024}),
         "HBM bandwidth x1.5": lambda c: (replace(c, hbm_bytes_per_s=1.5 * c.hbm_bytes_per_s), {}),
         "compute x1.5": lambda c: (replace(c, flops_per_s=1.5 * c.flops_per_s), {})}
for name, c in CANDIDATES.items():
    runs = [S.capacity(c, seed, start=1.0) for seed in SEEDS]
    g = [r[0] for r in runs]
    low, high = interval(g)
    rows += [{"config": name, **x} for r in runs for x in r[1]]
    # The first rate that misses the target shows what saturates.
    over = Counter(next(x["limiter"] for x in reversed(r[1])) for r in runs)
    out = {"goodput_mean": float(np.mean(g)), "goodput_ci95": [low, high], "limiter_past_capacity": dict(over)}
    if low > 0:
        out |= {"replicas": [replicas(TARGET, low), replicas(TARGET, high)],
                "cost_per_million": [cost_per_million(TARGET, low, c.price_per_hour),
                                     cost_per_million(TARGET, high, c.price_per_hour)]}
    if name in ("mha", "gqa"):
        out["gain_when_relaxed"] = {}
        for label, change in RELAX.items():
            c2, settings = change(c)
            relaxed = [S.capacity(c2, seed, start=0.6 * g[seed], **settings)[0] for seed in list(SEEDS)[:3]]
            out["gain_when_relaxed"][label] = float(np.mean(relaxed) / np.mean(g[:3]))
    summary[name] = out
    print(name, out)
ratio = summary["gqa"]["goodput_mean"] / summary["mha"]["goodput_mean"]
print(f"goodput ratio gqa/mha {ratio:.2f}; logical KV ratio 8; KV-capacity ratio 163/19 = {163 / 19:.2f}")
path = labkit.write_run(S.LAB, "goodput", rows, {
    "question": "How much of the KV-capacity ratio reaches SLO-goodput and cost?",
    "workload": {"target_rps": TARGET, "seeds": list(SEEDS), "slos": W.SLOS, "prefill_budget": 512},
    "aggregated_metrics": {**summary, "goodput_ratio_gqa_over_mha": ratio},
    "confidence": {"method": "Student t over seeded runs", "confidence_level": 0.95,
                   "intervals": {k: v["goodput_ci95"] for k, v in summary.items()}},
    "known_limitations": ["SIMULATED service times", "costs assume that each candidate passes the quality gate",
                          "the MHA model has no trained weights, and the README fixture fails the MoE long-context slice"]})
print(f"wrote {len(rows)} rows to {path}")
