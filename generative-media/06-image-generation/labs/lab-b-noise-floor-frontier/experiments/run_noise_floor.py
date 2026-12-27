"""Lab B experiment 1: FID against sample count, its real-vs-real floor, and prompt slices.

    python experiments/run_noise_floor.py
"""
from common import GENERATED, LAB, PROMPTS, features, labkit, real_images
import numpy as np
import torch
from quality import fid, real_floor, wins_needed, within_floor

REPS = 40
FULL, FAST = "full-28-cfg", "distilled-4"
pool = features(real_images(12000, 1))
rng = np.random.default_rng(0)
rows, by_n, slices = [], {}, {}


def model_fid(x, real, n):
    """Mean over REPS random subsets of n generated and n real images."""
    values = [fid(x[rng.permutation(len(x))[:n]], real[rng.permutation(len(real))[:n]]) for _ in range(REPS)]
    return float(np.mean(values)), values


print("all prompts: mean FID at n images per side")
for n in (100, 500, 1000, 4000):
    floor = real_floor(pool, n, REPS)
    low, high = np.quantile(floor, [0.025, 0.975])
    by_n[n] = {"floor_mean": float(floor.mean()), "floor_spread": float(high - low)}
    rows += [{"what": "floor", "n": n, "fid": float(v)} for v in floor]
    for name in (FULL, FAST):
        by_n[n][name], values = model_fid(GENERATED[name], pool, n)
        rows += [{"what": name, "n": n, "fid": float(v)} for v in values]
    by_n[n]["within_floor"] = within_floor(by_n[n][FULL], by_n[n][FAST], floor)
    print(f"  n={n:5d}  real-vs-real {floor.mean():.4f} (spread {high - low:.4f})  {FULL} {by_n[n][FULL]:.4f}  "
          f"{FAST} {by_n[n][FAST]:.4f}  within floor: {by_n[n]['within_floor']}")

print("prompt slices at n = 1000 (ring was never distilled)")
for k, prompt in enumerate(PROMPTS):
    real = features(real_images(8000, 2 + k, k))
    floor = real_floor(real, 1000, REPS)
    low, high = np.quantile(floor, [0.025, 0.975])
    s = {"floor_mean": float(floor.mean()), "floor_spread": float(high - low)}
    for name in (FULL, FAST):
        x = GENERATED[name][k::len(PROMPTS)]
        s[name] = fid(x, real[:1000])
        s[name + " variance ratio"] = float(x.var(0).sum() / real.var(0).sum())
    s["within_floor"] = within_floor(s[FULL], s[FAST], floor)
    slices[prompt] = s
    print(f"  {prompt:7s} floor {s['floor_mean']:.4f} (spread {s['floor_spread']:.4f})  {FULL} {s[FULL]:.4f}  {FAST} "
          f"{s[FAST]:.4f}  within floor: {s['within_floor']}  feature variance / real: "
          f"{s[FULL + ' variance ratio']:.2f}, {s[FAST + ' variance ratio']:.2f}")

tuned = [i for i in range(4000) if i % 4 != 3]
real_tuned = pool[[i for i in range(12000) if i % 4 != 3]]
only_tuned = {name: fid(GENERATED[name][tuned], real_tuned[:3000]) for name in (FULL, FAST)}
print("distilled prompts only, n = 3000:", {k: round(v, 4) for k, v in only_tuned.items()})

# The same real images, one side sent through a different resize. No model is involved.
a, b = real_images(4000, 50), real_images(4000, 51)
resize = {"none": lambda x: x}
for mode in ("nearest", "bilinear"):
    resize[mode] = lambda x, m=mode: torch.nn.functional.interpolate(
        torch.nn.functional.interpolate(x, scale_factor=0.5, mode=m), scale_factor=2, mode=m)
mismatch = {f"{p} vs {q}": fid(features(resize[p](a)), features(resize[q](b)))
            for p, q in (("none", "none"), ("none", "nearest"), ("none", "bilinear"), ("bilinear", "bilinear"))}
print("real vs real at n = 4000, by resize through 8x8:", {k: round(v, 4) for k, v in mismatch.items()})
print("blinded comparison: 20 pairs need", wins_needed(20), "wins")

path = labkit.write_run(LAB, "noise-floor", rows, {
    "question": "Is the FID difference between the full and the distilled model larger than sampling noise?",
    "workload": {"configuration": "16-d features of a toy encoder, 16x16 synthetic shapes"},
    "aggregated_metrics": {"by_n": by_n, "slices_n1000": slices, "distilled_prompts_only": only_tuned,
                           "resize_mismatch": mismatch},
    "confidence": {"method": f"95% range of {REPS} random splits", "confidence_level": 0.95, "intervals": "floor_spread"},
    "known_limitations": ["toy encoder, not Inception: values are not comparable with published FID",
                          "subsets are drawn from finite pools and overlap at large n",
                          "one set of 1000 generated images per slice"]})
print(f"wrote {len(rows)} rows to {path}")
