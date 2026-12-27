"""Lab A experiment 2: broken time contracts at training and at inference.

    python experiments/run_breaks.py
"""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from flow import cfm_loss, interpolate, target_velocity  # noqa: E402
from solvers import euler, time_grid  # noqa: E402
from toy import fit, independent_batches, rng, sample_data, sample_noise, sliced_w2  # noqa: E402

torch.set_num_threads(1)
SEEDS, STEPS, BATCH, SAMPLES, BUDGETS = (0, 1), 2400, 256, 8000, (2, 4, 8, 32, 128)


def mismatched_loss(model, x0, x1, t):
    """x_t is built with one time and the network is told another."""
    return (model(interpolate(x0, x1, t), t.roll(1)) - target_velocity(x0, x1)).square().sum(1).mean()


def flipped(field):
    return lambda x, t: field(x, 1 - t)


def shift_on_t(n, shift=3.0):
    """The Lesson GM5.3 shift, applied to t of this module instead of to the noise level."""
    return [shift * t / (1 + (shift - 1) * t) for t in time_grid(n)]


held_out = sample_data(SAMPLES, rng(900))
z = sample_noise(SAMPLES, rng(500))
rows = []
for seed in SEEDS:
    good, good_loss = fit(cfm_loss, independent_batches(BATCH, seed), STEPS, seed)
    bad, bad_loss = fit(mismatched_loss, independent_batches(BATCH, seed), STEPS, seed)
    for name, losses in (("matched", good_loss), ("mismatched", bad_loss)):
        rows.append({"kind": "loss", "seed": seed, "training": name, "final_loss": sum(losses[-300:]) / 300})
    for nfe in BUDGETS:
        arms = {"correct": (good, time_grid(nfe)), "correct, shift 3": (good, time_grid(nfe, 3.0)),
                "flipped t at inference": (flipped(good), time_grid(nfe)),
                "shift 3 on the wrong variable": (good, shift_on_t(nfe)),
                "trained with mismatched t": (bad, time_grid(nfe))}
        for arm, (field, grid) in arms.items():
            x = euler(field, z, grid)[-1]
            rows.append({"kind": "cell", "seed": seed, "arm": arm, "nfe": nfe, "sliced_w2": sliced_w2(x, held_out),
                         "spread": float(x.var(0).sum().sqrt()), "first_t": grid[:3], "last_t": grid[-3:]})

table = {}
print("target spread (root of total variance):", round(float(held_out.var(0).sum().sqrt()), 3))
for arm in dict.fromkeys(r["arm"] for r in rows if r["kind"] == "cell"):
    for nfe in BUDGETS:
        cell = [r for r in rows if r["kind"] == "cell" and r["arm"] == arm and r["nfe"] == nfe]
        v = [r["sliced_w2"] for r in cell]
        table[f"{arm} / nfe {nfe}"] = {"mean": sum(v) / len(v), "min": min(v), "max": max(v)}
        print(f"{arm:32s} NFE {nfe:3d}  sliced W2 {sum(v) / len(v):.3f} [{min(v):.3f}, {max(v):.3f}]"
              f"  spread {sum(r['spread'] for r in cell) / len(cell):.2f}")
for name in ("matched", "mismatched"):
    v = [r["final_loss"] for r in rows if r["kind"] == "loss" and r["training"] == name]
    table[f"final loss, {name}"] = sum(v) / len(v)
    print(f"final training loss, {name}: {sum(v) / len(v):.3f}")
path = labkit.write_run(LAB, "breaks", rows, {
    "question": "Which time mismatches disappear with more steps, and which do not?",
    "workload": {"configuration": f"Euler; {STEPS} training steps, batch {BATCH}, seeds {SEEDS}"},
    "aggregated_metrics": {"sliced_w2": table},
    "known_limitations": ["2-D toy; the size of each effect will differ on a real model"]})
print(f"wrote {len(rows)} rows to {path}")
