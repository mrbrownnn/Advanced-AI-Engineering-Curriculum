"""Lab E: word-start accuracy of attention DTW and forced alignment on synthetic clips.

Attention maps and CTC posteriors are generated, not taken from a model.

    python experiments/run_tolerance.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402
from align import attention_starts, forced_starts  # noqa: E402
from timing import TOLERANCES, after_pause, best_heads, head_scores, tolerance_curve, word_starts  # noqa: E402
from toy_attention import BASE_HEADS, attention, ctc_log_probs, make_clip  # noqa: E402

CLIPS = [make_clip(100 + i) for i in range(24)]
rows, summary = [], {}


def dtw_errors(clip, maps, heads, width=7):
    starts = attention_starts([maps[h] for h in heads], width)[1:-1]      # drop the prefix and end rows
    return word_starts(starts, clip.word_of_token) - clip.starts


def report(label, per_clip, keep=True):
    e = np.concatenate(per_clip)
    pause = np.concatenate([after_pause(c.starts, c.ends) for c in CLIPS])
    place = np.concatenate([["first"] + ["middle"] * (len(c.starts) - 2) + ["last"] for c in CLIPS])
    slices = {"all": np.ones(len(e), bool), "after pause": pause & (place != "first"), "no pause": ~pause & (place == "middle"),
              "first in window": place == "first", "last in window": place == "last"}
    out = {}
    for name, m in slices.items():
        curve = tolerance_curve(e[m])
        out[name] = {"within": {str(t): list(v) for t, v in curve.items()}, "median_error_s": float(np.median(e[m]))}
        if keep:
            print(f"{label:34s} {name:16s} n={m.sum():3} " + " ".join(f"<={int(t * 1000)}ms {c / n:.2f}" for t, (c, n) in curve.items())
                  + f"  median {np.median(e[m]) * 1000:+.0f} ms")
    within = np.array([[tolerance_curve(x)[t][0] / len(x) for t in (0.05, 0.20)] for x in per_clip])
    boot = within[np.random.default_rng(0).integers(0, len(within), (2000, len(within)))].mean(1)
    out["ci95_50ms"], out["ci95_200ms"] = ([float(q) for q in np.quantile(boot[:, k], [0.025, 0.975])] for k in (0, 1))
    summary[label] = out
    rows.extend({"method": label, "clip": 100 + i, "word": w, "error_s": float(x), "start_s": float(CLIPS[i].starts[w])}
                for i, es in enumerate(per_clip) for w, x in enumerate(es))


maps = {ck: [attention(c, ck, seed=i) for i, c in enumerate(CLIPS)] for ck in ("base", "tuned")}
for width in (1, 7, 15, 31):
    report(f"DTW, base, medfilt {width}", [dtw_errors(c, m, BASE_HEADS, width) for c, m in zip(CLIPS, maps["base"])], width == 7)
    a = summary[f"DTW, base, medfilt {width}"]["all"]["within"]
    print(f"medfilt {width:2}: " + " ".join(f"{t} s {c / n:.3f}" for t, (c, n) in a.items()))
report("forced alignment", [word_starts(forced_starts(ctc_log_probs(c, i), c.tokens), c.word_of_token) - c.starts
                            for i, c in enumerate(CLIPS)])

# BREAK 1: a fine-tuned checkpoint with the base model's head list, then a list chosen on calibration clips.
report("DTW, tuned, base head list", [dtw_errors(c, m, BASE_HEADS) for c, m in zip(CLIPS, maps["tuned"])])
calibration = [make_clip(900 + i) for i in range(4)]
found = best_heads([head_scores(attention(c, "tuned", seed=900 + i), c.row_spans) for i, c in enumerate(calibration)], 4)
print("heads found on 4 calibration clips:", found, "base list:", BASE_HEADS)
report("DTW, tuned, calibrated heads", [dtw_errors(c, m, found) for c, m in zip(CLIPS, maps["tuned"])])

# BREAK 2: the same sentence with and without 2 s of silence before the middle word.
pairs = []
for i in range(24):
    e = {}
    for extra in (0.0, 2.0):
        c = make_clip(300 + i, pause=0.0, extra_pause=extra)
        w = len(c.starts) // 2
        e[extra] = {"dtw": float(dtw_errors(c, attention(c, "base", seed=300 + i), BASE_HEADS)[w]),
                    "forced": float((word_starts(forced_starts(ctc_log_probs(c, 300 + i), c.tokens), c.word_of_token) - c.starts)[w])}
    pairs.append({"clip": 300 + i, "no_pause": e[0.0], "with_pause": e[2.0]})
summary["2 s pause, error of the next word"] = {
    f"{m}, {k}": [float(q) for q in np.quantile([p[k][m] for p in pairs], [0.1, 0.5, 0.9])]
    for m in ("dtw", "forced") for k in ("no_pause", "with_pause")}
for k, v in summary["2 s pause, error of the next word"].items():
    print(f"word after the inserted pause, {k:20s} 10/50/90% error {v[0] * 1000:+.0f} / {v[1] * 1000:+.0f} / {v[2] * 1000:+.0f} ms")
rows += [{"method": "pause pair", **p} for p in pairs]
path = labkit.write_run(LAB, "tolerance", rows, {
    "question": "How accurate are word starts at a tolerance that a product needs?",
    "workload": {"configuration": f"{len(CLIPS)} synthetic clips, 24 words each", "tolerances_s": list(TOLERANCES)},
    "aggregated_metrics": {"summary": summary, "calibrated_heads": [list(h) for h in found]},
    "confidence": {"method": "bootstrap over clips", "confidence_level": 0.95, "intervals": "ci95 fields in summary"},
    "known_limitations": ["generated attention and CTC posteriors, invented sizes in toy_attention.Shape",
                          "the ranking of the two methods follows from these sizes"]})
print(f"wrote {len(rows)} rows to {path}")
