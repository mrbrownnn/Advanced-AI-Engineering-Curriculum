"""Lab D experiment 2: what each fault costs a fixed toy recogniser, with paired intervals.

SER is a symbol error rate on synthetic sounds. It is not a word error rate of a real model.

    python experiments/run_cost.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-c-loudness-normalization")
from corpus import FAULTS, FS, VERSIONS, clean_clip, convert, store  # noqa: E402
from signals import lowpass  # noqa: E402
from toy_asr import EVAL_SNR, ToyASR, errors, paired_interval  # noqa: E402

CLIPS = 60
clips = [clean_clip(np.random.default_rng((7, i)), snr=EVAL_SNR) for i in range(CLIPS)]


def version(v):
    return lambda c, i: convert(convert(c.x, FS, 44100), 44100, FS, *VERSIONS[v])[:len(c.x)]


CONDITIONS = {"native": lambda c, i: c.x,
              **{name: (lambda f: lambda c, i: f(c, np.random.default_rng((8, i))).x)(f) for name, f in FAULTS.items()},
              "native, low-pass 4 kHz": lambda c, i: store(lowpass(c.x, FS, 4000)),
              "low-pass 4 kHz + noise": lambda c, i: store(
                  lowpass(c.x, FS, 4000) + 1e-3 * np.random.default_rng((9, i)).standard_normal(len(c.x))),
              "via 44.1 kHz, version 1.0": version("1.0"), "via 44.1 kHz, version 1.1": version("1.1")}
rows, table, share = [], {}, {}
for norm in ("none", "mean"):
    model, wrong = ToyASR(norm), {}
    for name, change in CONDITIONS.items():
        pairs = np.array([errors(model, change(c, i), c.labels) for i, c in enumerate(clips)])
        wrong[name], n = pairs[:, 0], pairs[:, 1]
        rows += [{"norm": norm, "condition": name, "clip": i, "errors": int(e), "symbols": int(m)}
                 for i, (e, m) in enumerate(pairs)]
        d, lo, hi = paired_interval(wrong["native"], wrong[name], n)
        table[f"{norm} / {name}"] = {"ser": float(wrong[name].sum() / n.sum()), "delta": d, "ci95": [lo, hi]}
        print(f"features norm={norm:4s} {name:26s} SER {wrong[name].sum() / n.sum():.3f}  "
              f"change {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    gap = {k: table[f"{norm} / {k}"]["delta"] for k in ("8 kHz upsampled", "native, low-pass 4 kHz")}
    share[norm] = gap["native, low-pass 4 kHz"] / gap["8 kHz upsampled"]
    d, lo, hi = paired_interval(wrong["8 kHz upsampled"], wrong["native, low-pass 4 kHz"], n)
    share[f"{norm}, low-pass minus upsampled"] = [d, lo, hi]
    print(f"  low-pass gap / upsampled gap = {share[norm]:.2f}; low-pass minus upsampled {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")

path = labkit.write_run(LAB, "cost", rows, {
    "question": "Does the missing band explain the cost of upsampled audio for this recogniser?",
    "workload": {"configuration": f"{CLIPS} clips, noise {EVAL_SNR[0]}-{EVAL_SNR[1]} dB below the signal"},
    "aggregated_metrics": {"ser": table, "low_pass_share_of_gap": share},
    "confidence": {"method": "paired bootstrap over clips", "confidence_level": 0.95, "intervals": "inside ser"},
    "known_limitations": ["toy recogniser on seven synthetic sounds; three of them live partly above 4 kHz by design",
                          "the direction of the bandwidth effect follows from that design"]})
print(f"wrote {len(rows)} rows to {path}")
