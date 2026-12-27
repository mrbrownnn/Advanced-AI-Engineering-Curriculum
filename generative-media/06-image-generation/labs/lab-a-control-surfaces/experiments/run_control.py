"""Lab A experiment 2: ControlNet scale, with a control map that agrees or disagrees with the prompt.

    python experiments/run_control.py
"""
from common import LAB, NOISE, PROMPT, SEEDS, STEPS, labkit, scores, summary
import torch
from control import ControlledDenoiser
from metrics import edge_f1
from nets import Denoiser, load, load_control
from pipeline import generate, request_cost
from shapes import edge_map, make_images

W = 3.0
base = load(Denoiser(), "base")
plain = generate(base, NOISE, PROMPT, steps=STEPS, w=W)
net = load_control(ControlledDenoiser(base))
maps = {"agrees": edge_map(make_images(PROMPT, 3)), "conflicts": edge_map(make_images((PROMPT + 1) % 4, 3))}
rows, table = [], {}


def measure(label, control, target, scale):
    images = generate(net, NOISE, PROMPT, steps=STEPS, w=W, control=control, control_scale=scale)
    f1 = edge_f1(edge_map(images.clamp(-1, 1)), target, tol=0)
    s = scores(images)
    table[label] = {**summary(s), "edge_f1": float(f1.mean())}
    rows.extend({"setting": label, "prompt": int(PROMPT[i]), "seed": i % SEEDS, "edge_f1": float(f1[i]),
                 "alignment": float(s["alignment"][i]), "right_shape": bool(s["right_shape"][i])} for i in range(len(PROMPT)))
    t = table[label]
    print(f"{label:34s} edge F1 {t['edge_f1']:.2f}  align {t['alignment']:5.1f} +-{t['alignment_se']:4.1f}  "
          f"right shape {t['right_shape']:.2f}  diversity {t['diversity']:.2f}  saturated {t['saturated']:.3f}", flush=True)
    return images


for kind, control in maps.items():
    for scale in (0.0, 0.25, 0.5, 1.0, 1.5):
        images = measure(f"map {kind}, scale={scale}", control, control, scale)
        if scale == 0:
            print(f"    largest pixel difference from the base model: {float((images - plain).abs().max()):.1e}")

# Wrong resolution. An 8x8 map is refused. Resized to 16x16 it is accepted, and thicker than any training map.
target = maps["agrees"]
small = target[:, :, ::2, ::2]
try:
    generate(net, NOISE, PROMPT, steps=STEPS, control=small)
    print("an 8x8 map was accepted without an error")
except ValueError as error:
    print("8x8 map refused:", error)
measure("8x8 map resized to 16x16, scale=1.0", torch.nn.functional.interpolate(small, scale_factor=2), target, 1.0)

path = labkit.write_run(LAB, "control", rows, {
    "question": "What does the control scale do to edge agreement and to prompt alignment?",
    "workload": {"configuration": f"toy model with a trained control branch, w={W}, {STEPS} steps, 4 prompts x {SEEDS} seeds; "
                                  f"base (E, F) per image {request_cost(STEPS, W)}, plus one branch pass per evaluation"},
    "aggregated_metrics": {"settings": table},
    "confidence": {"method": "standard error over 20 prompt-seed cells", "confidence_level": None, "intervals": {}},
    "known_limitations": ["16x16 synthetic shapes", "edge F1 uses tol=0; tol=1 is too forgiving at this size"]})
print(f"wrote {len(rows)} rows to {path}")
