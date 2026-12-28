"""Lab C experiment 1: patchify against the convolution, and what odd sizes do.

    python experiments/run_patchify.py
"""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from patches import dropped_fraction, grid_shape, patchify, serve_plan  # noqa: E402
from tiny_vit import load  # noqa: E402

rows = []
torch.manual_seed(0)
for name in ("toy-clip", "toy-siglip"):
    conv = load(name).conv
    x = torch.randn(4, 3, 56, 56)
    a = conv(x).flatten(2).transpose(1, 2)
    b = patchify(x, 8) @ conv.weight.flatten(1).T + (0 if conv.bias is None else conv.bias)
    wrong = x.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 4, 5, 1).flatten(1, 2).flatten(2)     # channel last
    c = wrong @ conv.weight.flatten(1).T + (0 if conv.bias is None else conv.bias)
    rows.append({"encoder": name, "max_diff": float((a - b).abs().max()), "channel_last_same_shape": c.shape == a.shape,
                 "channel_last_max_diff": float((a - c).abs().max())})
    print(f"{name}: reshape against conv, max difference {rows[-1]['max_diff']:.1e}; "
          f"channel-last flattening has the same shape and differs by {rows[-1]['channel_last_max_diff']:.2f}")
yy, xx = torch.meshgrid(torch.arange(24.), torch.arange(32.), indexing="ij")
first = patchify(torch.stack([yy, xx])[None], 8)[0].reshape(-1, 2, 64)[:, :, 0].int().tolist()
print("top-left pixel (row, column) of each patch of a 24 x 32 coordinate image:", first)
print("train size 224, P = 16")
for h, w in ((224, 224), (225, 225), (230, 230), (239, 239), (240, 240), (384, 384), (112, 448)):
    r = {"h": h, "w": w, "grid": grid_shape(h, w, 16), "dropped": dropped_fraction(h, w, 16),
         "transformers_off": serve_plan(h, w, 224, 16, "transformers", False),
         "transformers_on": serve_plan(h, w, 224, 16, "transformers", True), "timm": serve_plan(h, w, 224, 16, "timm")}
    rows.append(r)
    print(f"  {h} x {w}: grid {r['grid']}, dropped {r['dropped']:.3f}; transformers off: {r['transformers_off']}, "
          f"on: {r['transformers_on']}; timm: {r['timm']}")
print("wrote", labkit.write_run(LAB, "patchify", rows, {
    "question": "Do two patchify paths agree, and which odd sizes pass silently?",
    "workload": {"configuration": "toy conv weights; plans for a 224 px, P 16 model"},
    "aggregated_metrics": {"rows": rows},
    "known_limitations": ["library plans follow the lesson's code trace; no library was run"]}))
