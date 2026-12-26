"""Lab A experiment 2: bytes autograd REALLY saves in a tiny layer, by policy and length (CPU).

    python experiments/run_measured.py
"""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from ledger import layer_activation_bytes  # noqa: E402
from measure import saved_activation_bytes  # noqa: E402
from tiny_layer import TinyLayer  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)
H, HEADS = 64, 4
layer = TinyLayer(H, HEADS)
rows = []
for s in (32, 128, 512, 1024):
    x = torch.randn(1, s, H, requires_grad=True)
    for policy in ("none", "selective", "full"):
        got = saved_activation_bytes(lambda: layer(x, policy), exclude=list(layer.parameters()))
        model = 2 * layer_activation_bytes(s, 1, H, HEADS, 1, policy)      # the formula assumes 2-byte elements
        rows.append({"seq": s, "policy": policy, "measured_bytes": got, "formula_bytes_4byte": model})
        print(f"s={s:5d} {policy:9s} measured {got / 1e6:8.3f} MB   formula at 4 bytes {model / 1e6:8.3f} MB   "
              f"ratio {got / model:.2f}")
base = {(r["seq"], r["policy"]): r["measured_bytes"] for r in rows}
summary = {f"s={s}": {p: 1 - base[s, p] / base[s, "none"] for p in ("selective", "full")} for s in (32, 128, 512, 1024)}
print("share of saved bytes removed:", {k: {p: round(v, 3) for p, v in d.items()} for k, d in summary.items()})
path = labkit.write_run(LAB, "measured", rows, {
    "question": "Do real saved bytes follow the linear and quadratic terms of the formula?",
    "workload": {"configuration": f"one float32 layer, h={H}, heads={HEADS}, batch 1, CPU"},
    "aggregated_metrics": {"share_removed": summary},
    "known_limitations": ["a different layer from the one behind the published constants, so expect other constants",
                          "saved tensors only; workspace and temporary tensors are not counted"]})
print(f"wrote {len(rows)} rows to {path}")
