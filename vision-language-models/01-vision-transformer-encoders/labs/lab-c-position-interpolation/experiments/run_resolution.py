"""Lab C experiment 2: serve a 56 px encoder at other sizes with three position kernels.

200 scenes are drawn exactly at every size, so no image is resized except in the "to 56" control.

    python experiments/run_resolution.py
"""
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from patches import KERNELS, grid_shape, resize_positions  # noqa: E402
from resample import resize  # noqa: E402
from scenes import draw, random_scene  # noqa: E402
from tiny_vit import cosine, load, top1  # noqa: E402

SIZES = (32, 40, 48, 56, 57, 60, 64, 72, 80, 96, 112)
rng = np.random.default_rng(99)
scenes = [random_scene(rng) for _ in range(200)]
images = {s: np.stack([draw(sc, s)[0] for sc in scenes]) for s in SIZES}
models = {name: load(name) for name in ("toy-clip", "toy-siglip")}


def run(model, imgs, pos):
    x = (torch.from_numpy(imgs).float() / 255 - torch.tensor(model.cfg.mean)) / torch.tensor(model.cfg.std)
    out = model(x.permute(0, 3, 1, 2), pos)
    g = grid_shape(*imgs.shape[1:3], model.cfg.patch)
    maps = out["patches"].transpose(1, 2).reshape(len(imgs), -1, *g)
    return out["pooled"], F.adaptive_avg_pool2d(maps, 7).flatten(2).transpose(1, 2)


def tables(model, g):
    """The three kernels, and three ways to get it wrong. Each returns a table for grid g."""
    pos, p = model.pos, model.cfg.prefix
    old = model.cfg.grid
    arms = {k: resize_positions(pos, g, k, p) for k in KERNELS}
    flipped = pos[p:].reshape(old, old, -1).transpose(0, 1).reshape(old * old, -1)
    arms["transposed first"] = resize_positions(torch.cat([pos[:p], flipped]), g, "bicubic", p)
    if p:                                    # the CLS row is treated as patch 0, and the last patch as CLS
        moved = resize_positions(torch.cat([pos[-1:], pos[:-1]]), g, "bicubic", p)
        arms["CLS not separated"] = torch.cat([moved[1:], moved[:1]])
    arms["no positions"] = torch.cat([pos[:p], torch.zeros(g[0] * g[1], pos.shape[1])])
    return arms


rows, embeddings = [], {}
for name, model in models.items():
    pooled0, patch0 = run(model, images[56], None)
    for size in SIZES:
        g = grid_shape(size, size, 8)
        arms = {k: run(model, images[size], t) for k, t in tables(model, g).items()}
        arms["image resized to 56"] = run(model, np.stack([resize(i, 56, 56) for i in images[size]]), None)
        for arm, (pooled, patch) in arms.items():
            embeddings[name, size, arm] = pooled
            c, ok = cosine(pooled, pooled0), top1(model, pooled, scenes).mean(0)
            rows.append({"encoder": name, "size": size, "grid": g[0], "stretch": g[0] / 7, "arm": arm,
                         "pooled_cos": float(c.mean()), "pooled_cos_p5": float(c.quantile(.05)), "pooled_cos_max": float(c.max()),
                         "patch_cos": float(cosine(patch, patch0).mean()), "top1_shape": ok[0], "top1_colour": ok[1],
                         "top1_cell": ok[2]})

ARMS = [*KERNELS, "image resized to 56", "transposed first", "CLS not separated", "no positions"]
for name in models:
    for metric in ("pooled_cos", "patch_cos", "top1_shape", "top1_cell"):
        print(f"\n{name}: {metric}\n{'size':>22s}" + "".join(f"{s:7d}" for s in SIZES))
        for arm in ARMS:
            c = [r for r in rows if (r["encoder"], r["arm"]) == (name, arm)]
            if c:
                print(f"{arm:>22s}" + "".join(f"{r[metric]:7.3f}" for r in c))
kernel_gap = {}
print("\nmean pooled cosine BETWEEN kernels at the same size (1 means the kernel does not matter)")
for name in models:
    for a, b in ((0, 1), (0, 2), (1, 2)):
        gaps = {s: float(cosine(embeddings[name, s, KERNELS[a]], embeddings[name, s, KERNELS[b]]).mean()) for s in SIZES}
        kernel_gap[f"{name}: {KERNELS[a]} vs {KERNELS[b]}"] = gaps
        print(f"  {name:11s}{KERNELS[a]:>11s} vs {KERNELS[b]:12s}" + "".join(f"{v:7.3f}" for v in gaps.values()))
print("wrote", labkit.write_run(LAB, "resolution", [{k: (float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}
                                                    for r in rows], {
    "question": "How far does an embedding move when positions are interpolated, and does the kernel matter?",
    "workload": {"configuration": "200 scenes drawn at 11 sizes, 2 toy encoders trained at 56 px, P 8"},
    "aggregated_metrics": {"cosine_between_kernels": kernel_gap,
                           "pooled_cos": {f"{r['encoder']} / {r['arm']} / {r['size']}": r["pooled_cos"] for r in rows}},
    "known_limitations": ["7 x 7 trained grid", "larger inputs also make the shapes larger in patches, not only the table",
                          "toy encoders without scale augmentation beyond radius 0.13-0.22"]}))
