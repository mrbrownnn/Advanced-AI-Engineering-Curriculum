"""Lab A experiment 2: what each break does to the step-0 checks and to a short training run.

    python experiments/run_breaks.py        # about 15 s
"""
import pathlib
import sys

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_init import prepare  # noqa: E402
from dit import TinyDiT  # noqa: E402
from toy_task import TASK, held_out_loss, strip_patchify, strip_unpatchify, train  # noqa: E402

torch.set_num_threads(1)


def healthy(model, seed):
    pass


def gate_bias(model, seed):
    """Leave 0.01 in the attention gate bias of every block."""
    with torch.no_grad():
        for b in model.blocks:
            b.adaLN[-1].bias[2 * TASK.width:3 * TASK.width] = 0.01


def strip_patches(model, seed):
    model.to_tokens, model.to_grid = strip_patchify, strip_unpatchify


rows = []
for name, change in (("healthy", healthy), ("gate bias 0.01", gate_bias), ("strip patches", strip_patches),
                     ("bugged_init.prepare", prepare)):
    for seed in range(3):
        torch.manual_seed(seed)
        model = TinyDiT(TASK)
        change(model, seed)
        g = torch.Generator().manual_seed(seed)
        x, h, c = torch.randn(2, 2, 8, 8, generator=g), torch.randn(2, 16, 32, generator=g), torch.randn(2, 32, generator=g)
        with torch.no_grad():
            identity = max((b(h, c) - h).abs().max().item() for b in model.blocks)
            round_trip = torch.equal(model.to_grid(model.to_tokens(x, 2), 2, 8, 8), x)
        train(model, seed=seed)
        rows.append({"variant": name, "seed": seed, "identity_error": identity, "patch_round_trip": round_trip,
                     "params": sum(p.numel() for p in model.parameters()), "held_out_loss": held_out_loss(model)})

summary = {}
for name in dict.fromkeys(r["variant"] for r in rows):
    group = [r for r in rows if r["variant"] == name]
    losses = [r["held_out_loss"] for r in group]
    summary[name] = {"identity_error": max(r["identity_error"] for r in group),
                     "round_trip": all(r["patch_round_trip"] for r in group), "held_out_loss": losses}
    print(f"{name:20s} identity error {summary[name]['identity_error']:.1e}  round trip {summary[name]['round_trip']}  "
          f"params {group[0]['params']}  held-out loss " + " ".join(f"{v:.3f}" for v in losses))
path = labkit.write_run(LAB, "breaks", rows, {
    "question": "Which breaks do the step-0 checks catch, and which show only in training?",
    "workload": {"configuration": f"synthetic plane-wave denoising, 300 Adam steps, 3 seeds, {TASK}"},
    "aggregated_metrics": summary,
    "known_limitations": ["synthetic latents and a 32-wide model", "loss differences do not transfer to image quality"]})
print(f"wrote {len(rows)} rows to {path}")
