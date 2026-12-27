"""Lab C experiment 1: what each length rule delivers for a requested length change. Exact arithmetic
on synthetic predictions.

    python experiments/run_control.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from lengths import achieved_ratio, fs2_frames, matcha_frames, vits_frames, zero_share  # noqa: E402

CONTROLS = (0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0)
SHORT_SHARE = 0.10        # assumed share of very short symbols, median 0.9 frames
RULES = {"FastSpeech 2": fs2_frames, "VITS": vits_frames, "Matcha": matcha_frames}


def predictions(short_share, seed=0, sentences=100):
    """Predicted durations in frames. All three rules get the same w, each in its own notation."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(sentences):
        n = int(rng.integers(15, 80))
        median = np.where(rng.random(n) < short_share, 0.9, 6.5)
        out.append(median * np.exp(rng.normal(0, 0.45, n)))
    return out


rows, table = [], {}
for share in (0.0, SHORT_SHARE):
    w = predictions(share)
    print(f"\nshort symbols {share:.0%}: achieved length ratio (share of symbols with zero frames)")
    print("requested     " + "".join(f"{c:>15}" for c in CONTROLS))
    for name, rule in RULES.items():
        data = [np.log(x + 1) if name == "FastSpeech 2" else np.log(x) for x in w]
        cells = {str(c): {"ratio": float(achieved_ratio(rule, data, c)), "zero_share": zero_share(rule, data, c)}
                 for c in CONTROLS}
        table[f"{name}, short {share}"] = cells
        print(f"{name:14s}" + "".join(f"{v['ratio']:>8.3f} ({v['zero_share']:.3f})" for v in cells.values()))
        rows += [{"rule": name, "short_share": share, "control": c, "sentence": k, "frames": rule(d, c).tolist()}
                 for c in CONTROLS for k, d in enumerate(data[:10])]
word = np.log([0.45])
print("\none-symbol word, predicted 0.45 frames, control 1.0:",
      {"FastSpeech 2": fs2_frames(np.log([1.45])).tolist(), "VITS": vits_frames(word).tolist(),
       "Matcha": matcha_frames(word).tolist()})
path = labkit.write_run(LAB, "control", rows, {
    "question": "How far is the delivered length change from the requested one?",
    "workload": {"configuration": "100 synthetic sentences, 15-79 symbols, log-normal durations"},
    "aggregated_metrics": {"cells": table},
    "known_limitations": ["synthetic predictions; the arithmetic is the rules', the durations are not a model's"]})
print(f"wrote {len(rows)} rows to {path}")
