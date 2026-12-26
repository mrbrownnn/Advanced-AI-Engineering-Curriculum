"""Lab B experiment 2: rank without alpha, target sets at matched size, and merge drift.

    python experiments/run_mechanics.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402
import toylm  # noqa: E402
import toyworld as w  # noqa: E402

labkit.use_impl(LAB)
from lora import LoRALinear, apply_lora  # noqa: E402
from lowbit import quantize_blocks  # noqa: E402

SEEDS, LR, EPOCHS = (0, 1, 2), 3e-3, 4
rng = np.random.default_rng(5)
items = [w.ticket_fields(rng) for _ in range(900)]
examples = [(w.ticket_prompt(f), w.full_record(f)) for f in dict.fromkeys(items)]
train, test = examples[:500], examples[500:800]
probe = toylm.pad([p + r for p, r in test[:100]])
rows = []


def adapters(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def score(model):
    return float(w.grade(toylm.generate(model, [p for p, _ in test], 14), test).mean())


def trained(targets, r, alpha, seed, rslora=False, four_bit=False):
    torch.manual_seed(seed)
    model = toylm.load_base()
    if four_bit:
        quantize_blocks(model)
    apply_lora(model, targets, r, alpha, rslora)
    toylm.fit(model, train, epochs=EPOCHS, lr=LR, seed=seed)
    return model


def merged_copy(source, dtype):
    """The original base in `dtype`, with the trained deltas of `source` merged in."""
    model = toylm.load_base().to(dtype)
    with torch.no_grad():
        for name, m in source.named_modules():
            if isinstance(m, LoRALinear):
                weight = model.get_submodule(name).weight
                weight.copy_(weight.float() + m.delta_weight())
    return model


QV, ALL = ("q_proj", "v_proj"), toylm.ALL_LINEAR
SETTINGS = {"all r=4 alpha=8": (ALL, 4, 8, False), "all r=16 alpha=8": (ALL, 16, 8, False),
            "all r=16 alpha=32": (ALL, 16, 32, False), "all r=16 alpha=8 rslora": (ALL, 16, 8, True),
            "q,v r=17 alpha=34 (same size as all r=4)": (QV, 17, 34, False)}
for label, (targets, r, alpha, rslora) in SETTINGS.items():
    for seed in SEEDS:
        model = trained(targets, r, alpha, seed, rslora)
        rows.append({"part": "configuration", "setting": label, "seed": seed, "scaling": adapters(model)[0].scaling,
                     "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                     "delta_norm": sum(m.delta_weight().square().sum().item() for m in adapters(model)) ** 0.5,
                     "target_accuracy": score(model)})
    part = [x for x in rows if x.get("setting") == label]
    print(f"{label:42s} s={part[0]['scaling']:<4g} params {part[0]['trainable_params']:6d}  "
          f"|update| {np.mean([x['delta_norm'] for x in part]):5.2f}  "
          f"accuracy {' '.join(format(x['target_accuracy'], '.3f') for x in part)}")

for base in ("fp32", "4-bit"):
    model = trained(ALL, 4, 8, 0, four_bit=base == "4-bit")
    with torch.no_grad():
        reference = model(probe)
        for dtype in (torch.float32, torch.bfloat16):
            merged = merged_copy(model, dtype)
            logits = merged(probe).float()
            row = {"part": "merge", "trained_on": base, "merged_into": str(dtype).removeprefix("torch."),
                   "max_logit_error": float((logits - reference).abs().max()),
                   "mean_logit_error": float((logits - reference).abs().mean()),
                   "argmax_changed": float((logits.argmax(-1) != reference.argmax(-1)).float().mean()),
                   "accuracy_unmerged": score(model), "accuracy_merged": score(merged)}
            rows.append(row)
            print(f"trained on {base:5s} merged into {row['merged_into']:8s}: logit error max {row['max_logit_error']:.2e} "
                  f"mean {row['mean_logit_error']:.2e}  next-token argmax changed {row['argmax_changed']:.2%}  "
                  f"accuracy {row['accuracy_unmerged']:.3f} -> {row['accuracy_merged']:.3f}")
path = labkit.write_run(LAB, "mechanics", rows, {
    "question": "What do rank, alpha, target set, and merge precision change on a trained toy adapter?",
    "workload": {"configuration": f"{len(train)} ticket records, {EPOCHS} epochs, lr {LR}, {len(test)} held-out records"},
    "aggregated_metrics": {"rows": rows},
    "known_limitations": ["toy decoder and synthetic task", "uniform 4-bit format, not NF4", "one learning rate"]})
print(f"wrote {len(rows)} rows to {path}")
