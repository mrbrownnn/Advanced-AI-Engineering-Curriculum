"""Lab B experiment 1: the guidance frontier, with and without rescale and a negative prompt.

    python experiments/run_sweep.py

Every arm uses the same starting noise. All scales are in the diffusers convention.
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from guidance import calls_per_image  # noqa: E402
from metrics import diversity, saturation, value_at_alignment  # noqa: E402
from sampler import sample  # noqa: E402
from toy_world import COLORS, DIM, PATTERNS, World, alignment, clipped_fraction, decode, tokenize  # noqa: E402

SCALES = (1, 3, 5, 7.5, 10, 15, 20)
GROUPS, SEEDS = 16, 4                     # 16 groups of 4 seeds per prompt
PROMPTS = [f"{c} {p}" for c in COLORS for p in PATTERNS] + list(COLORS)
PHI = 0.7
noise = np.random.default_rng(0).standard_normal((GROUPS * SEEDS, DIM))

rows, curves = [], {}
print("arm                       w  align   sat  divers  clipped  calls/image  us/image")
for steps in (20, 50):
    for arm, phi, negative in (("plain", 0.0, False), (f"rescale {PHI}", PHI, False), ("negative prompt", 0.0, True)):
        curve = []
        for w in SCALES:
            cell = []
            for prompt in PROMPTS:
                color = prompt.split()[0]
                neg = tokenize("green" if color == "yellow" else "yellow") if negative else ()
                world, start = World(), time.perf_counter()
                z = sample(world, tokenize(prompt), w, steps, noise, phi, neg)
                spent = time.perf_counter() - start
                rgb = decode(z)
                cell.append({"steps": steps, "arm": arm, "w": w, "prompt": prompt,
                             "alignment": float(alignment(rgb, tokenize(prompt)).mean()),
                             "saturation": float(saturation(rgb).mean()),
                             "diversity": float(np.mean([diversity(g) for g in np.split(rgb, GROUPS)])),
                             "clipped": clipped_fraction(z), "calls_per_image": world.rows / len(z),
                             "us_per_image": 1e6 * spent / len(z)})
                assert cell[-1]["calls_per_image"] == calls_per_image(steps, w)
            rows += cell
            mean = {k: float(np.mean([r[k] for r in cell])) for k in
                    ("alignment", "saturation", "diversity", "clipped", "calls_per_image", "us_per_image")}
            curve.append({"w": w, **mean})
            print(f"{steps:2d} steps, {arm:15s} {w:4} {mean['alignment']:6.3f} {mean['saturation']:5.3f} {mean['diversity']:7.4f}"
                  f" {mean['clipped']:8.3f} {mean['calls_per_image']:12.0f} {mean['us_per_image']:9.0f}")
        curves[f"{arm}, {steps} steps"] = curve

print("\nsaturation and diversity where each arm first reaches a given alignment")
matched = []
for steps in (20, 50):
    for target in (0.80, 0.82, 0.84, 0.86, 0.88):
        line = {"steps": steps, "alignment": target}
        for arm in ("plain", f"rescale {PHI}"):
            c = curves[f"{arm}, {steps} steps"]
            for key in ("saturation", "diversity"):
                line[f"{arm} {key}"] = value_at_alignment([p["alignment"] for p in c], [p[key] for p in c], target)
        matched.append(line)
        print("  " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in line.items()))

print("\nrescale minus plain, per prompt, at the alignment that plain reaches with scale w")
paired = []
for steps in (20, 50):
    for w in (7.5, 15):
        diffs = {"saturation": [], "diversity": []}
        for prompt in PROMPTS:
            pick = {arm: [r for r in rows if (r["steps"], r["arm"], r["prompt"]) == (steps, arm, prompt)]
                    for arm in ("plain", f"rescale {PHI}")}
            base = next(r for r in pick["plain"] if r["w"] == w)
            other = pick[f"rescale {PHI}"]
            for key, out in diffs.items():
                v = value_at_alignment([r["alignment"] for r in other], [r[key] for r in other], base["alignment"])
                if v is not None:
                    out.append(v - base[key])
        for key, d in diffs.items():
            paired.append({"steps": steps, "plain_w": w, "metric": key, "mean_difference": float(np.mean(d)),
                           "prompts_lower": sum(v < 0 for v in d), "prompts": len(d)})
            print(f"  {steps} steps, plain w = {w}: {key} {np.mean(d):+.4f}, lower for {sum(v < 0 for v in d)} of {len(d)} prompts")
path = labkit.write_run(LAB, "sweep", rows, {
    "question": "What does guidance trade, and does rescale lower saturation at matched alignment?",
    "workload": {"configuration": f"{len(PROMPTS)} prompts, {GROUPS} groups of {SEEDS} seeds, shared noise", "phi": PHI},
    "aggregated_metrics": {"curves": curves, "matched": matched, "paired": paired},
    "known_limitations": ["exact denoiser on a Gaussian mixture; no model error",
                          "alignment is a cosine to a known target, not a CLIP score",
                          "times are of the toy on this CPU"]})
print(f"wrote {len(rows)} rows to {path}")
