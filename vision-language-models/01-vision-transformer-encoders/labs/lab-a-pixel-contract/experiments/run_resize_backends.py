"""Lab A experiment 2: "the same" antialiased bicubic resize in two arithmetics.

An 8-bit two-pass resizer (Pillow's published method, rewritten in NumPy) against PyTorch's float kernel.
The level statistics come from bugged_levels.py. rho and delta_max come from your tensor_diff.

    python experiments/run_resize_backends.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_levels import compare_levels  # noqa: E402
from geometry_ops import CLIP_MEAN, CLIP_STD  # noqa: E402
from pixels import normalize, tensor_diff  # noqa: E402
from resample import resize  # noqa: E402
from scenes import draw, random_scene  # noqa: E402

rng = np.random.default_rng(1)
sources = {}
for i in range(4):
    s = random_scene(rng)
    sources[f"smooth-{i}"] = draw(s, 450, 600)[0]
    sources[f"grainy-{i}"] = draw(s, 450, 600, noise=25, seed=i)[0]
sources["checker"] = np.repeat(255 * (np.indices((450, 600)).sum(0) // 3 % 2)[..., None], 3, 2).astype(np.uint8)
rows = []
for name, img in sources.items():
    for size in (56, 224, 336, 672):
        a, b = resize(img, size, size, "torch"), resize(img, size, size, "pil8")
        delta, rho = tensor_diff(normalize(a, CLIP_MEAN, CLIP_STD), normalize(b, CLIP_MEAN, CLIP_STD))
        rows.append({"image": name, "size": size, **{f"levels_{k}": v for k, v in compare_levels(a, b).items()},
                     "tensor_delta_max": delta, "tensor_rho": rho, "bit_identical": bool(np.array_equal(a, b))})
summary = {}
for kind in ("smooth", "grainy", "checker"):
    for size in (56, 224, 336, 672):
        c = [r for r in rows if r["image"].startswith(kind) and r["size"] == size]
        summary[f"{kind} / {size}"] = agg = {
            "mean_levels": float(np.mean([r["levels_mean"] for r in c])), "max_levels": max(r["levels_max"] for r in c),
            "rho": float(np.mean([r["tensor_rho"] for r in c])), "tensor_delta_max": max(r["tensor_delta_max"] for r in c),
            "within_bounds": sum(r["levels_within_bounds"] for r in c), "bit_identical": sum(r["bit_identical"] for r in c),
            "n": len(c)}
        print(f"{kind:8s}{size:4d} px  mean {agg['mean_levels']:7.3f}  max {agg['max_levels']:3d} levels  rho {agg['rho']:.3f}  "
              f"tensor delta_max {agg['tensor_delta_max']:.4f}  in bounds {agg['within_bounds']}/{len(c)}  "
              f"identical {agg['bit_identical']}/{len(c)}")
print("wrote", labkit.write_run(LAB, "resize-backends", rows, {
    "question": "How far apart are an 8-bit and a float antialiased bicubic resize?",
    "workload": {"configuration": "9 synthetic 450 x 600 images, 4 output sizes, squash"},
    "aggregated_metrics": summary,
    "known_limitations": ["the 8-bit side is a NumPy port of the method, not the Pillow library",
                          "the PyTorch side is F.interpolate on float32, then rounded"]}))
