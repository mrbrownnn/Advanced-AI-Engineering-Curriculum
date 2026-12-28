"""Lab C experiment 3: free vectors for all 780 pairs of 40 documents. No encoder and no images.

    python experiments/run_topk_sets.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from topk_sets import all_sets, curve_solution, margins, realized_share, set_loss  # noqa: E402

torch.set_num_threads(1)
N, STEPS = 40, 800
SETS = all_sets(N, 2)
rows, table = [], {}


def train(dim, seed, unit_length):
    torch.manual_seed(seed)
    q, d = (torch.nn.Parameter(torch.randn(n, dim)) for n in (len(SETS), N))
    opt = torch.optim.Adam([q, d], lr=0.05)
    norm = (lambda x: torch.nn.functional.normalize(x, dim=1)) if unit_length else (lambda x: x)
    scale = 30.0 if unit_length else 1.0
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = 0.05 * (1 - step / STEPS) + 1e-3
        loss = set_loss(scale * norm(q), norm(d), SETS)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return norm(q).detach().numpy().astype(float), norm(d).detach().numpy().astype(float)


def relative_margin(q, d):
    """Smallest margin over all pairs, with both sides scaled to length at most 1."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return float(margins(q, d / np.linalg.norm(d, axis=1).max(), SETS).min())


for unit_length in (False, True):
    for dim in (2, 4, 8, 16):
        r = []
        for seed in range(3):
            q, d = train(dim, seed, unit_length)
            r.append(realized_share(q, d, SETS))
            rows.append({"vectors": "cosine" if unit_length else "inner product", "D": dim, "seed": seed,
                         "realized_share": r[-1], "smallest_margin": relative_margin(q, d)})
        key = f"trained, {rows[-1]['vectors']}, D={dim}"
        table[key] = {"mean": float(np.mean(r)), "min": min(r), "max": max(r), "smallest_margin": rows[-1]["smallest_margin"]}
        print(f"{key:34s} realized {np.mean(r):.3f} (seeds {min(r):.3f} to {max(r):.3f}), "
              f"smallest margin, last seed {rows[-1]['smallest_margin']:+.4f}", flush=True)

q, d = curve_solution(N)
for name, kind in (("float64", np.float64), ("float32", np.float32), ("float16", np.float16)):
    # store the vectors in low precision, score them exactly
    a, b = q.astype(kind).astype(float), d.astype(kind).astype(float)
    table[f"curve, D=4, {name}"] = r = {"realized": realized_share(a, b, SETS), "smallest_margin": relative_margin(a, b)}
    rows.append({"vectors": f"curve {name}", "D": 4, **r})
    print(f"constructed on a curve, D=4, {name}: realized {r['realized']:.3f}, smallest margin {r['smallest_margin']:+.1e}")

print("wrote", labkit.write_run(LAB, "topk-sets", rows, {
    "question": "How many of all top-2 sets can free vectors realize, by training and by construction?",
    "workload": {"configuration": f"{N} documents, {len(SETS)} pairs, Adam, {STEPS} steps, 3 seeds per dimension"},
    "aggregated_metrics": table,
    "known_limitations": ["free vectors, not a trained retriever", "the realized share depends on optimizer and steps"]}))
