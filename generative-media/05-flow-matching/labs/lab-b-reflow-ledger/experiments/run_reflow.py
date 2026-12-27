"""Lab B experiment 1: one reflow round, three training seeds.

Real training of a toy model. The step cost of 3 forward-equivalents is assumed.

    python experiments/run_reflow.py
"""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-nfe-frontier")
torch.set_num_threads(1)
from common import BATCH, HELD_OUT, NFES, NOISE, SAMPLES, curve, reflow_round, train_base  # noqa: E402
from reflow import break_even_samples, cheapest_nfe, forward_equivalents, straightness  # noqa: E402
from toy import rng, sample_data, sliced_w2  # noqa: E402

SEEDS, PAIRS, GENERATION_STEPS, TRAIN_STEPS, TOLERANCE = (0, 1, 2), 20_000, 32, 1500, 1.15

floor = [sliced_w2(HELD_OUT, sample_data(SAMPLES, rng(901 + i))) for i in range(10)]
print(f"floor: two fresh target samples are {min(floor):.3f} to {max(floor):.3f} apart")
cost = forward_equivalents(PAIRS, GENERATION_STEPS, TRAIN_STEPS, BATCH)
print(f"one-time cost of the round: {cost:,.0f} forward-equivalents "
      f"({PAIRS * GENERATION_STEPS / cost:.0%} pair generation)")
rows, summary = [], {}
for seed in SEEDS:
    base, base_loss = train_base(seed)
    student, student_loss = reflow_round(base, PAIRS, GENERATION_STEPS, TRAIN_STEPS, seed)
    curves = {}
    for name, model, losses in (("base", base, base_loss), ("reflow", student, student_loss)):
        s, curves[name] = straightness(model, NOISE[:1000], 32), curve(model)
        rows += [{"seed": seed, "model": name, "nfe": n, "sliced_w2": d, "straightness": s}
                 for n, d in curves[name].items()]
        rows += [{"seed": seed, "model": name, "step": i, "loss": sum(losses[i:i + 25]) / 25}
                 for i in range(0, len(losses), 25)]
        print(f"seed {seed} {name:6s} S {s:.3f}  final loss {sum(losses[-200:]) / 200:.3f}  sliced W2 "
              + "  ".join(f"NFE {n}: {d:.3f}" for n, d in curves[name].items()))
    limit = TOLERANCE * curves["base"][32]              # acceptable: within 15% of the base at 32 NFE
    before, after = cheapest_nfe(curves["base"], limit), cheapest_nfe(curves["reflow"], limit)
    repaid = break_even_samples(cost, before, after) if after else None
    summary[f"seed {seed}"] = {"limit": limit, "base_nfe": before, "reflow_nfe": after, "break_even_samples": repaid,
                               "break_even_against_32": break_even_samples(cost, 32, after) if after else None}
    print(f"seed {seed} cheapest acceptable NFE: base {before}, reflow {after}; break-even {repaid} samples, "
          f"or {summary[f'seed {seed}']['break_even_against_32']} if the base is held at 32 NFE")
path = labkit.write_run(LAB, "reflow", rows, {
    "question": "Does one reflow round lower S and improve 1-2 NFE quality, and what happens at 32 NFE?",
    "workload": {"configuration": f"{PAIRS} pairs from {GENERATION_STEPS} Euler steps, {TRAIN_STEPS} training steps, "
                                  f"batch {BATCH}, NFE {NFES}"},
    "aggregated_metrics": {"one_time_forward_equivalents": cost, "floor": floor, "by_seed": summary},
    "confidence": {"method": "one result per training seed", "confidence_level": None, "intervals": "see by_seed"},
    "known_limitations": ["2-D toy; not evidence about image models", "3 forward-equivalents per step is assumed"]})
print(f"wrote {len(rows)} rows to {path}")
