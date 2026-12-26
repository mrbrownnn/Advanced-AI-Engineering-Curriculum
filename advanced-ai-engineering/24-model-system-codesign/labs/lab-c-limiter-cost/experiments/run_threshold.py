"""Lab C experiment 3: the inter-node bandwidth at which the MoE candidate becomes cheaper. SIMULATED.

    python experiments/run_threshold.py
"""
from dataclasses import replace

import numpy as np

import sweep as S
from economics import cost_per_million, dominates, goodput_needed, switching_point
from sweep import W, labkit

BANDWIDTHS, SEEDS, TARGET = (30, 60, 100, 200, 400), range(3), 30.0
MARGINS = {"cost": 100.0, "chat_p99_tpot_ms": 1.0}      # smallest differences that matter
rows, summary = [], {}

line = [4.5 + 0.09 * bw for bw in (50, 100)]
print("README Lesson 24.6 line:", {f"price ratio {r}": switching_point([50, 100], line, goodput_needed(5.6, 1, r))
                                   for r in (1.6, 2.0, 2.4)})


def measure(c, **settings):
    """Mean goodput, and chat P99 TPOT at the highest rate that meets the target."""
    goodputs, tails = [], []
    for seed in SEEDS:
        g, runs = S.capacity(c, seed, step=1.0, **settings)
        rows.extend({"settings": settings, "network_GB_s": c.network_bytes_per_s / 1e9, **r} for r in runs)
        goodputs.append(g)
        tails += [r["chat_p99_tpot_ms"] for r in runs if r["goodput"] == g and g > 0]
    return float(np.mean(goodputs)), max(tails, default=float("inf"))


def objectives(c, g, tail):
    return {"passes": g > 0, "cost": cost_per_million(TARGET, g, c.price_per_hour) if g > 0 else float("inf"),
            "chat_p99_tpot_ms": tail}


SCENARIOS = {"base": {}, "prefill budget 2048": {"budget": 2048}, "60% documents": {"documents": 0.6},
             "60% documents, prefill budget 2048": {"documents": 0.6, "budget": 2048}}
for name, settings in SCENARIOS.items():
    g_a, tail_a = measure(W.GQA, **settings)
    a = objectives(W.GQA, g_a, tail_a)
    curve, verdict = {}, {}
    for bw in BANDWIDTHS:
        c = replace(W.MOE, network_bytes_per_s=bw * 1e9)
        g, tail = measure(c, **settings)
        b = objectives(c, g, tail)
        curve[bw] = g
        verdict[bw] = {"cost": b["cost"], "chat_p99_tpot_ms": tail,
                       "dominance": "gqa" if dominates(a, b, MARGINS) else "moe" if dominates(b, a, MARGINS) else "none"}
    points = {f"price ratio {r}": switching_point(list(curve), list(curve.values()), goodput_needed(g_a, 1, r))
              for r in (1.6, 2.0, 2.4)}
    summary[name] = {"gqa_goodput": g_a, "gqa": a, "moe_goodput_by_GB_s": curve, "moe": verdict,
                     "goodput_needed_at_ratio_2": goodput_needed(g_a, 1, 2.0), "switching_GB_s": points}
    print(name, {k: v for k, v in summary[name].items() if k != "moe"})
    print("   ", {bw: v["dominance"] for bw, v in verdict.items()}, {bw: round(v["cost"]) for bw, v in verdict.items()})
path = labkit.write_run(S.LAB, "threshold", rows, {
    "question": "At which inter-node bandwidth does the decision switch, and in which scenarios?",
    "workload": {"target_rps": TARGET, "seeds": list(SEEDS), "rate_step": 1.0},
    "aggregated_metrics": summary,
    "known_limitations": ["SIMULATED", "a point estimate from three seeds; a threshold is not a probability",
                          "quality gate assumed to pass for both"]})
print(f"wrote {len(rows)} rows to {path}")
