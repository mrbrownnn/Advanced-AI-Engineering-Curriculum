"""Lab C: probe every layer of two frozen toy encoders, then a weighted sum of all layers.

    python experiments/run_probes.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from probes import paired_interval  # noqa: E402
from toyssl import LAYERS, World, load_encoder  # noqa: E402
from training import extract, fit  # noqa: E402

torch.set_num_threads(1)
SEEDS, EQUAL, MANY, FEW = (0, 1, 2), 120, 500, 10
world, rows, summary = World(), [], {}


def record(checkpoint, task, probe, seed, steps, result):
    rows.append({"checkpoint": checkpoint, "task": task, "probe": probe, "seed": seed, "steps": steps, **result})
    return result["error"]


for name in ("toy-cluster", "toy-denoise"):
    encoder = load_encoder(name)
    data = {s: extract(encoder, world, s) for s in SEEDS}
    for task in ("phone", "speaker"):
        print(f"\n{name}, {task}: error over {len(SEEDS)} seeds, {EQUAL} steps per probe")
        single = [[record(name, task, f"layer{l}", s, EQUAL, fit(data[s], task, slice(l, l + 1), EQUAL, s))
                   for s in SEEDS] for l in range(LAYERS + 1)]
        mixed = [fit(data[s], task, steps=EQUAL, seed=s) for s in SEEDS]
        weighted = [record(name, task, "weighted", s, EQUAL, r) for s, r in zip(SEEDS, mixed)]
        losses = [np.mean([r["train_loss"] for r in rows if (r["checkpoint"], r["task"], r["probe"]) == (name, task, f"layer{l}")])
                  for l in range(LAYERS + 1)]
        raw = [fit(data[s], task, steps=EQUAL, seed=s, normalize=False) for s in SEEDS]
        for s, r in zip(SEEDS, raw):
            record(name, task, "weighted, raw scales", s, EQUAL, r)
        pi = np.mean([r["weights"] for r in mixed], axis=0)
        pi_raw = np.mean([r["weights"] for r in raw], axis=0)
        print("state      " + "".join(f"{l:7d}" for l in range(LAYERS + 1)) + "   weighted")
        print("error      " + "".join(f"{np.mean(e):7.3f}" for e in single) + f"{np.mean(weighted):11.3f}")
        print("weight     " + "".join(f"{p:7.3f}" for p in pi))
        print("raw weight " + "".join(f"{p:7.3f}" for p in pi_raw))
        print("train loss " + "".join(f"{l:7.3f}" for l in losses) + f"{np.mean([r['train_loss'] for r in mixed]):11.3f}")
        best = int(np.argmin([np.mean(e) for e in single]))
        few = [record(name, task, "weighted", s, FEW, fit(data[s], task, steps=FEW, seed=s)) for s in SEEDS]
        many = [record(name, task, f"layer{LAYERS}", s, MANY, fit(data[s], task, slice(LAYERS, None), MANY, s))
                for s in SEEDS]
        out = {"best_layer": best, "layer_error": [float(np.mean(e)) for e in single], "weights": pi.tolist(),
               "weighted_error": float(np.mean(weighted)),
               "last_minus_weighted": paired_interval(single[-1], weighted),
               "best_minus_weighted": paired_interval(single[best], weighted),
               "unequal_budget_last_minus_weighted": paired_interval(many, few)}
        for key in ("last_minus_weighted", "best_minus_weighted", "unequal_budget_last_minus_weighted"):
            print(f"{key:36s} {out[key][0]:+.3f}  95% interval [{out[key][1]:+.3f}, {out[key][2]:+.3f}]")
        summary[f"{name}/{task}"] = {k: list(v) if isinstance(v, tuple) else v for k, v in out.items()}

path = labkit.write_run(LAB, "probes", rows, {
    "question": "Does a weighted sum of layers match or beat the last layer, and where does the weight go?",
    "workload": {"train_utterances": 240, "test_utterances": 120, "frames": 40, "seeds": len(SEEDS),
                 "steps": EQUAL, "unequal_steps": {"last layer": MANY, "weighted": FEW}},
    "aggregated_metrics": summary,
    "confidence": {"method": "paired Student t over probe seeds", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["toy encoders on synthetic features; one pre-training run per recipe",
                          "a seed changes the probe data and initialization, not the encoder"]})
print(f"\nwrote {len(rows)} rows to {path}")
