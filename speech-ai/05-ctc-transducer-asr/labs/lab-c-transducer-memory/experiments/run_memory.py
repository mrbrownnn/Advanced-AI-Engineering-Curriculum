"""Lab C experiment 1: peak tensor memory and step time of the dense, tiled and pruned loss.

Real measurements of PyTorch on your CPU, on random inputs. Not k2, torchaudio or a GPU kernel.

    python experiments/run_memory.py
"""
import pathlib
import sys
import time

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from peakmem import PeakMemory  # noqa: E402
from rnnt_model import TinyTransducer  # noqa: E402
from transducer import (batch_joint_bytes, dense_lattice, joint_bytes, lattice_loss, prune_starts,  # noqa: E402
                        pruned_lattice, simple_lattice, tiled_lattice)

T, D, S, TILE = 125, 48, 5, 5


def step(kind, m, enc, pred, y):
    b, t, u = enc.shape[0], torch.full((enc.shape[0],), enc.shape[1]), torch.full((enc.shape[0],), y.shape[1])
    if kind == "dense":
        return lattice_loss(*dense_lattice(m.joiner, enc, pred, y, 0), t, u).sum()
    if kind == "tiled":
        return lattice_loss(*tiled_lattice(m.joiner, enc, pred, y, 0, TILE), t, u).sum()
    am, lm = m.simple_am(enc), m.simple_lm(pred)
    bl, tl = simple_lattice(am, lm, y, 0)
    simple = lattice_loss(bl, tl, t, u).sum()
    g_blank, g_token = torch.autograd.grad(simple, (bl, tl), retain_graph=True)
    occ = -g_blank.clone()
    occ[..., :-1] -= g_token
    starts = torch.tensor(np.stack([prune_starts(o.numpy(), S) for o in occ]))
    return simple + lattice_loss(*pruned_lattice(m.joiner, enc, pred, y, starts, S, 0), t, u).sum()


rows = []
for b, u, v in [(1, 20, 512), (1, 60, 512), (1, 120, 512), (2, 60, 512), (1, 60, 1024)]:
    torch.manual_seed(0)
    m = TinyTransducer(v, d=D)
    y = torch.randint(1, v, (b, u))
    enc0 = torch.randn(b, T, D)
    for kind in ("dense", "tiled", "pruned"):
        ms = []
        for rep in range(3):
            m.zero_grad()
            enc = enc0.clone().requires_grad_()
            if rep == 0:
                with PeakMemory() as mem:
                    step(kind, m, enc, m.predict(y, 0), y).backward()
            else:
                start = time.perf_counter()
                step(kind, m, enc, m.predict(y, 0), y).backward()
                ms.append(1000 * (time.perf_counter() - start))
        logits = joint_bytes(b, {"tiled": TILE}.get(kind, T), S if kind == "pruned" else u + 1, v)
        rows.append({"kind": kind, "B": b, "T": T, "U": u, "V": v, "logit_bytes": logits, "peak_bytes": mem.peak,
                     "step_ms": min(ms)})
        print(f"B {b} U {u:3d} V {v:4d} {kind:6s} logits {logits / 1e6:6.2f} MB  peak {mem.peak / 1e6:7.2f} MB  "
              f"ratio {mem.peak / logits:5.2f}  step {min(ms):6.1f} ms")
u_cells = {k: [r["peak_bytes"] for r in rows if r["kind"] == k and r["B"] == 1 and r["V"] == 512]
           for k in ("dense", "tiled", "pruned")}
growth = {k: x[2] / x[0] for k, x in u_cells.items()}
print("peak at U 120 over peak at U 20:", {k: round(g, 2) for k, g in growth.items()}, "; formula for dense:", round(121 / 21, 2))

# Length bucketing: 512 synthetic utterances of 2-20 s at 12.5 frames/s with 2-4 tokens/s.
rng = np.random.default_rng(0)
seconds = rng.uniform(2, 20, 512)
lengths = [(int(12.5 * s), int(s * r)) for s, r in zip(seconds, rng.uniform(2, 4, 512))]
useful = sum(joint_bytes(1, t, u + 1, 1024) for t, u in lengths)
buckets = {}
for name, order in {"random order": lengths, "sorted by T": sorted(lengths), "sorted by T * U": sorted(lengths, key=lambda x: x[0] * x[1])}.items():
    sizes = [batch_joint_bytes(order[i:i + 16], 1024) for i in range(0, 512, 16)]
    buckets[name] = {"total_over_useful": sum(sizes) / useful, "largest_batch_GB": max(sizes) / 1e9}
    print(f"{name:16s} padded / useful bytes {sum(sizes) / useful:.2f}, largest batch {max(sizes) / 1e9:.2f} GB")
print("wrote", labkit.write_run(LAB, "memory", rows, {
    "question": "How do dense, tiled and pruned transducer losses scale with U?",
    "workload": {"configuration": f"T {T}, d {D}, s_range {S}, tile {TILE} frames, random inputs, fp32"},
    "aggregated_metrics": {"peak_growth_U20_to_U120": growth, "bucketing": buckets},
    "known_limitations": ["live tensor bytes, not allocator or process memory", "PyTorch on one CPU thread",
                          "pruned peak includes the simple loss", "bucketing sizes are arithmetic, fp32 logits only"]}))
