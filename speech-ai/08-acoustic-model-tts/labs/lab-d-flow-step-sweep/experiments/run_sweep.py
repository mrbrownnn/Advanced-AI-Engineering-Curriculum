"""Lab D: steps x guidance x schedule on a synthetic voice with an exact velocity field.

Costs are counted in network predictions. Nothing here is a latency or a quality score of a real model.

    python experiments/run_sweep.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.append(str(LAB / "starter"))   # toy_voice.py is provided in starter/ only
import labkit  # noqa: E402

labkit.use_impl(LAB)
from solver import paired_change, sample, schedule  # noqa: E402
from toy_voice import EPSS_TABLE, Voice  # noqa: E402

SENTENCES, TOKENS, SEEDS = 30, 12, 2
METRICS = ("content_error", "similarity", "off_mode")

voice, rng = Voice(), np.random.default_rng(1)
sentence = np.tile(np.repeat(np.arange(SENTENCES), TOKENS), SEEDS)
c = np.tile(rng.integers(0, len(voice.content), SENTENCES * TOKENS), SEEDS)
s = np.tile(np.repeat(rng.integers(0, len(voice.speaker), SENTENCES), TOKENS), SEEDS)
x0 = np.random.default_rng(2).normal(size=(len(c), 12))
field = voice.field(c, s)


def score(grid, strength, first):
    x, n = sample(field, x0, grid, strength, first)
    return {"content_error": voice.content_error(x, c), "similarity": voice.similarity(x, s),
            "off_mode": voice.off_mode(x, c, s)}, n


settings = []
for strength in (0.0, 2.0):
    for coef in (None, -1.0):
        for steps in (1, 2, 3, 4, 7, 16, 32):
            for first in ((True, False) if strength else (True,)):
                settings.append((steps, strength, coef, None, first))
    settings += [(7, strength, coef, EPSS_TABLE, True) for coef in (None, -1.0)]
settings.append((8, 2.0, None, EPSS_TABLE, True))

reference = {w: score(schedule(64, -1.0), w, True)[0] for w in (0.0, 2.0)}
rows = []
print("change = paired difference from 64 swayed steps at the same guidance, by sentence, +- standard error")
print("steps cfg  sway table first  predictions | content error | similarity |  off-mode  | change in error   | change in similarity")
for steps, strength, coef, table, first in settings:
    got, n = score(schedule(steps, coef, table), strength, first)
    change = {m: paired_change(got[m], reference[strength][m], sentence) for m in METRICS}
    row = {"steps": steps, "cfg": strength, "sway": coef, "table": bool(table), "guide_first": first, "predictions": n,
           **{m: float(got[m].mean()) for m in METRICS}, **{f"change_{m}": list(change[m]) for m in METRICS}}
    rows.append(row)
    print(f"{steps:5d} {strength:3.0f} {str(coef):>5s} {'yes' if table else '-':>5s} {'yes' if first else 'no':>5s}  "
          f"{n:11d} | {row['content_error']:13.3f} | {row['similarity']:10.3f} | {row['off_mode']:10.2f} | "
          f"{change['content_error'][0]:+.3f} +- {change['content_error'][1]:.3f}  | "
          f"{change['similarity'][0]:+.3f} +- {change['similarity'][1]:.3f}")
real = np.array([voice.modes(c, s)[i, k] for i, k in enumerate(rng.integers(0, 2, len(c)))]) + rng.normal(0, 0.15, x0.shape)
real_scores = {"content_error": float(voice.content_error(real, c).mean()),
               "similarity": float(voice.similarity(real, s).mean()), "off_mode": float(voice.off_mode(real, c, s).mean())}
print("real tokens:", {k: round(v, 3) for k, v in real_scores.items()})
path = labkit.write_run(LAB, "sweep", rows, {
    "question": "Which score degrades first when steps are removed, and what does first-step guidance add?",
    "workload": {"configuration": f"{SENTENCES} synthetic sentences x {TOKENS} tokens x {SEEDS} seeds, paired noise"},
    "aggregated_metrics": {"real_tokens": real_scores},
    "confidence": {"method": "standard error over sentences", "confidence_level": None, "intervals": "in raw rows"},
    "known_limitations": ["exact velocity of a Gaussian mixture, no trained network", "no audio, no ASR, no listeners"]})
print(f"wrote {len(rows)} rows to {path}")
