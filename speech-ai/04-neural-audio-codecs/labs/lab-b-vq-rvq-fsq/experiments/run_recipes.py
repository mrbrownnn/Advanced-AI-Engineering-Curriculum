"""Lab B: train one toy codec per recipe and measure usage, gradients and reconstruction.

Held-out frames come from new utterances of the same synthetic speakers.

    python experiments/run_recipes.py
"""
import math
import pathlib
import sys
from dataclasses import asdict

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402
from quantizers import fsq, rvq_decode, usage  # noqa: E402
from synth import corpus  # noqa: E402
from toy_codec import Recipe, commit_gradients, replace, train  # noqa: E402

base = Recipe()
RECIPES = {
    "base": base,
    "no detach": replace(base, detach=False),
    "gradient codebook": replace(base, update="gradient"),
    "no dead-code replacement": replace(base, dead_below=0),
    "lookup in the full latent": replace(base, lookup=base.latent),
    "full latent, no replacement": replace(base, lookup=base.latent, dead_below=0),
    "level 2 starts far away": replace(base, far_level=1),
    "level 2 far, no replacement": replace(base, far_level=1, dead_below=0),
    "8 levels of 8": replace(base, size=8, levels=8),
    "one VQ of 256": replace(base, size=256, levels=1),
    "one VQ of 256, no replacement": replace(base, size=256, levels=1, dead_below=0),
    "FSQ 8x6x5": replace(base, kind="fsq", levels=1),
}
SEEDS = (0, 1)

train_mel = np.concatenate([u.mel for u in corpus("clean", 48, seed=1)])
test_mel = np.concatenate([u.mel for u in corpus("clean", 36, seed=2)])
mean, std = train_mel.mean(0), train_mel.std()
x, y = (torch.tensor((m - mean) / std, dtype=torch.float32) for m in (train_mel, test_mel))

rows, summary = [], {}
for name, recipe in RECIPES.items():
    runs = []
    for seed in SEEDS:
        r = replace(recipe, seed=seed)
        codec, replaced = train(r, x)
        codes = codec.codes(y)
        size = math.prod(r.fsq_levels) if r.kind == "fsq" else r.size
        with torch.no_grad():
            if r.kind == "fsq":
                errors = [float(((codec.decode(fsq(codec.latents(y), list(r.fsq_levels))) - y) ** 2).mean())]
            else:
                errors = [float(((codec.decode(rvq_decode(codes, codec.books, q)) - y) ** 2).mean())
                          for q in range(1, r.levels + 1)]
        level = [usage(codes[:, q], size) for q in range(codes.shape[1])]
        runs.append({"recipe": name, "seed": seed, "settings": asdict(r), "bits": codes.shape[1] * math.log2(size),
                     "size": size, "perplexity": [u["perplexity"] for u in level], "dead": [u["dead"] for u in level],
                     "rmse_db_by_levels": [math.sqrt(e) * std for e in errors],
                     "commit_grad_norm": commit_gradients(codec, y[:1024]) if r.kind == "rvq" else None,
                     "replaced_last_100_steps": sum(replaced[-100:])})
    rows += runs
    avg = lambda key: np.mean([r[key] for r in runs], axis=0)
    summary[name] = {"bits": runs[0]["bits"], "perplexity_over_size": (avg("perplexity") / runs[0]["size"]).tolist(),
                     "dead": avg("dead").tolist(), "rmse_db_by_levels": avg("rmse_db_by_levels").tolist(),
                     "commit_grad_norm": avg("commit_grad_norm").tolist() if recipe.kind == "rvq" else None}
    s, f = summary[name], lambda v, d=2: " ".join(f"{a:.{d}f}" for a in v)
    print(f"{name:30s} {s['bits']:.1f} bits | perplexity/K {f(s['perplexity_over_size'])} | dead {f(s['dead'], 0)} | "
          f"RMSE dB {f(s['rmse_db_by_levels'])}" + (f" | grad {f(s['commit_grad_norm'], 4)}" if s["commit_grad_norm"] else ""))

path = labkit.write_run(LAB, "recipes", rows, {
    "question": "Which recipes waste codebook entries, and does level 2..Q commitment reach the encoder?",
    "workload": {"configuration": f"synthetic vowels, {len(x)} training and {len(y)} held-out mel frames, {len(SEEDS)} seeds"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy autoencoder over log-mel frames; no waveform and no adversarial loss",
                          "300 training steps; usage in a long training run can differ"]})
print(f"wrote {len(rows)} rows to {path}")
