"""Lab A experiment 1: guidance scale, negative prompts, guidance interval, and image-to-image strength.

    python experiments/run_guidance.py
"""
import time

from common import LAB, NOISE, PROMPT, SEEDS, STEPS, labkit, scores, summary
import torch
from nets import ABAR, CallLog, Denoiser, load
from pipeline import generate, request_cost, schedule
from shapes import make_images

models = {"noisy captions": load(Denoiser(), "base"), "clean captions": load(Denoiser(), "base-clean")}
n, rows, table = len(PROMPT), [], {}


def measure(label, model, *, w, **kw):
    start = time.perf_counter()
    with CallLog(model) as log:
        images = generate(model, NOISE, PROMPT, steps=STEPS, w=w, **kw)
    wall = 1000 * (time.perf_counter() - start) / n
    e, f = request_cost(STEPS, w, **{k: v for k, v in kw.items() if k in ("strength", "guided", "batched")})
    s = scores(images)
    cost = {"E": sum(log.batches) / n, "F": len(log.batches), "E_predicted": e, "F_predicted": f, "wall_ms_per_image": wall}
    table[label] = {**summary(s), **cost}
    rows.extend({"setting": label, "prompt": int(PROMPT[i]), "seed": i % SEEDS, "alignment": float(s["alignment"][i]),
                 "right_shape": bool(s["right_shape"][i]), "saturated": float(s["saturated"][i])} for i in range(n))
    t = table[label]
    print(f"{label:38s} align {t['alignment']:5.1f} +-{t['alignment_se']:4.1f}  right shape {t['right_shape']:.2f}  "
          f"diversity {t['diversity']:.2f}  saturated {t['saturated']:.3f}  E {t['E']:.0f}/{e}  F {t['F']}/{f}  "
          f"{wall:5.1f} ms", flush=True)
    return images


for name, model in models.items():
    for w in (1.0, 3.0, 5.0, 7.5, 12.0):
        measure(f"{name}, w={w:g}", model, w=w)
base = models["noisy captions"]
measure("w=5, guided steps 8-19 only", base, w=5.0, guided=(8, 20))
measure("w=5, separate branch calls", base, w=5.0, batched=False)

negative = (PROMPT + 1) % 4
changes = {}
for w in (1.0, 5.0):
    plain, neg = (generate(base, NOISE, PROMPT, steps=STEPS, w=w, negative=k) for k in (None, negative))
    changes[f"w={w:g}"] = float((plain - neg).abs().mean())
print("mean pixel change from a negative prompt:", changes)

# Image-to-image: the init image shows the NEXT prompt's shape, so prompt and init disagree.
init, other = make_images(negative, 1), make_images(negative, 2)
leak = {}
for strength in (0.3, 0.6, 0.9, 1.0):
    out = measure(f"image-to-image, strength={strength}", base, w=5.0, init=init, strength=strength)
    second = generate(base, NOISE, PROMPT, steps=STEPS, w=5.0, init=other, strength=strength)
    leak[strength] = {"distance_to_init": float((out - init).abs().mean()),
                      "change_when_init_is_swapped": float((out - second).abs().mean())}
    print(f"    distance to init {leak[strength]['distance_to_init']:.3f}, "
          f"change when the init image is swapped {leak[strength]['change_when_init_is_swapped']:.3f}")
print(f"init image weight at the first timestep of strength 1.0: {float(ABAR[schedule(STEPS)[0]].sqrt()):.3f}")

path = labkit.write_run(LAB, "guidance", rows, {
    "question": "What do guidance scale and strength do to alignment, diversity, and denoiser work?",
    "workload": {"configuration": f"toy pixel diffusion model, 4 prompts x {SEEDS} seeds, {STEPS} DDIM steps"},
    "aggregated_metrics": {"settings": table, "negative_prompt_change": changes,
                           "image_to_image": {str(k): v for k, v in leak.items()}},
    "confidence": {"method": "standard error over 20 prompt-seed cells", "confidence_level": None, "intervals": {}},
    "known_limitations": ["16x16 synthetic shapes", "the alignment encoder was trained on the same shapes",
                          "wall time is one unwarmed CPU run per setting"]})
print(f"wrote {len(rows)} rows to {path}")
