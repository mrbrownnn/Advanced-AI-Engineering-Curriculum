"""Lab B experiment 2: very high scale, mixed-up conventions, a dropped branch, a truncated prompt.

    python experiments/run_breaks.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from conditioning import pack_prompt  # noqa: E402
from guidance import from_paper_scale, to_paper_scale  # noqa: E402
from metrics import diversity, saturation  # noqa: E402
from sampler import sample  # noqa: E402
from toy_world import (BOS, DIM, EOS, PAD, World, alignment, allowed_modes, clipped_fraction, decode, schedule,  # noqa: E402
                       tokenize)

noise = np.random.default_rng(1).standard_normal((64, DIM))
prompt = tokenize("red stripes")
rows = []


def report(name, z, ids=prompt):
    rgb = decode(z)
    rows.append({"case": name, "alignment": float(alignment(rgb, ids).mean()), "saturation": float(saturation(rgb).mean()),
                 "diversity": diversity(rgb), "clipped": clipped_fraction(z), "latent_std": float(z.std())})
    print(f"{name:46s} " + "  ".join(f"{k} {v:.3f}" for k, v in rows[-1].items() if k != "case"))


def without_uncond(w, steps):
    """The branch is skipped to save time, but the scale is still applied: eps = w * eps_cond."""
    world, z, ab = World(), noise.copy(), schedule(steps)
    mask = np.repeat(allowed_modes(prompt)[None], len(z), axis=0)
    for now, after in zip(ab[:-1], ab[1:]):
        eps = w * world.denoise(z, now, mask)
        z = np.sqrt(after) * (z - np.sqrt(1 - now) * eps) / np.sqrt(now) + np.sqrt(1 - after) * eps
    return z


def run(w, ids=prompt):
    return sample(World(), ids, w, 50, noise)


report("w = 7.5 (intended)", run(7.5))
report("7.5 sent to a tool that expects w'", run(from_paper_scale(7.5)))
report("w' = 7.5 converted the wrong way (w' - 1)", run(to_paper_scale(7.5)))
report("w = 50", run(50))
report("w = 1.5 (intended)", run(1.5))
report("1.5 sent to a tool that expects w'", run(from_paper_scale(1.5)))
report("no unconditional branch, w = 1.5", without_uncond(1.5, 50))
report("no unconditional branch, w = 7.5", without_uncond(7.5, 50))

long = tokenize("a detailed photo of the red " + "and detailed " * 3 + "background with stripes")
for limit in (32, 12):
    ids, dropped = pack_prompt(long, limit, BOS, EOS, PAD)
    z = run(7.5, ids)
    report(f"{len(long)} content tokens, limit {limit}, dropped {len(dropped)}", z)
    if dropped:
        same = np.array_equal(z, run(7.5, long[:limit - 2]))
        rows.append({"case": "truncated equals the shorter prompt, same seeds", "identical": bool(same)})
        print(f"  same images as the prompt without its last {len(dropped)} tokens: {same}")
path = labkit.write_run(LAB, "breaks", rows, {
    "question": "Which guidance or conditioning mistake produces which symptom?",
    "workload": {"configuration": "red stripes, 64 seeds, 50 steps, shared noise"},
    "aggregated_metrics": {r["case"]: r for r in rows},
    "known_limitations": ["exact denoiser on a Gaussian mixture; a real denoiser reacts differently far off its data"]})
print(f"wrote {len(rows)} rows to {path}")
