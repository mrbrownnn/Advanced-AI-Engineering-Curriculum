"""Lab C experiment 2: targets and limiter, peak division, and gain against clipping on a toy recogniser.

    python experiments/run_normalize.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from loudness import integrated_lufs, rms_dbfs  # noqa: E402
from normalize import emilia_style, normalize  # noqa: E402
from signals import utterance  # noqa: E402
from toy_asr import EVAL_SNR, ToyASR, errors, noisy_clip, paired_interval  # noqa: E402

FS, rows, summary = 16000, [], {}

print("normalization of 40 clips at -45 to -20 dBFS, half of them with a loud click")
rng = np.random.default_rng(0)
clips = []
for i in range(40):
    x, _ = utterance(rng, FS, level_db=rng.uniform(-45, -20), noise_db=-75)
    if i % 2:
        x[len(x) // 2] = 0.5
    clips.append(x)
for target in (-23.0, -20.0):
    for limiter in (False, True):
        reports = [normalize(x, FS, target, limiter=limiter)[1] for x in clips]
        rows += [{"part": "normalize", "clip": i, "target": target, "limiter": limiter, **vars(r)}
                 for i, r in enumerate(reports)]
        miss = [abs(r.output_lufs - target) for r in reports]
        summary[f"target {target}, limiter {limiter}"] = s = {
            "naive_clips_with_clipping": sum(r.would_clip > 0 for r in reports),
            "actions": {a: sum(r.action == a for r in reports) for a in sorted({r.action for r in reports})},
            "worst_true_peak_dbtp": max(r.output_dbtp for r in reports),
            "clips_off_target_by_more_than_1_lu": sum(m > 1 for m in miss), "worst_miss_lu": max(miss)}
        print(f"  target {target} limiter {limiter}: {s}")

x = clips[0] * 10 ** ((-32 - rms_dbfs(clips[0])) / 20)
a, b = emilia_style(x), emilia_style(x * 10 ** (9 / 20))
emilia = {"input_lufs": [integrated_lufs(x, FS), integrated_lufs(x * 10 ** (9 / 20), FS)],
          "output_lufs": [integrated_lufs(a, FS), integrated_lufs(b, FS)], "max_abs_diff": float(np.abs(a - b).max()),
          "output_lufs_of_all_clips": [min(integrated_lufs(emilia_style(c), FS) for c in clips),
                                       max(integrated_lufs(emilia_style(c), FS) for c in clips)]}
print(f"gain toward -20 dBFS, then peak division: {emilia}")

print("gain and clipping on a toy recogniser (SER = symbol error rate; not a real speech model)")
rng = np.random.default_rng(1)
test = [noisy_clip(rng, EVAL_SNR) for _ in range(80)]


def gain(d):
    return lambda x: x * 10 ** (d / 20)


def clip_fraction(p):
    """Saturate the largest p of the samples. The level of the rest does not change."""
    return lambda x: np.clip(x, -np.quantile(np.abs(x), 1 - p), np.quantile(np.abs(x), 1 - p))


CONDITIONS = {"clean": gain(0), **{f"gain {d:+d} dB": gain(d) for d in (-12, -6, -3, 3, 6, 12)},
              **{f"clip {p:.1%}": clip_fraction(p) for p in (0.001, 0.01, 0.05, 0.2)}}
ser = {}
for norm in ("none", "mean"):
    model = ToyASR(norm)
    result = {}
    for name, change in CONDITIONS.items():
        pairs = [errors(model, change(x), labels) for x, labels in test]
        result[name] = pairs
        rows += [{"part": "toy_asr", "norm": norm, "condition": name, "clip": i, "errors": e, "symbols": n}
                 for i, (e, n) in enumerate(pairs)]
    base, n = np.array(result["clean"]).T
    for name, pairs in result.items():
        e = np.array(pairs)[:, 0]
        d, lo, hi = paired_interval(base, e, n)
        ser[f"{norm} / {name}"] = {"ser": float(e.sum() / n.sum()), "delta": d, "ci95": [lo, hi]}
        print(f"  features norm={norm:4s} {name:12s} SER {e.sum() / n.sum():.3f}  change {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")

path = labkit.write_run(LAB, "normalize", rows, {
    "question": "Does the level step reach its target without clipping, and does level or clipping cost more?",
    "workload": {"configuration": "synthetic clips; toy recogniser trained at -29 to -23 dBFS"},
    "aggregated_metrics": {"normalize": summary, "emilia_style": emilia, "toy_ser": ser},
    "confidence": {"method": "paired bootstrap over clips", "confidence_level": 0.95, "intervals": "inside toy_ser"},
    "known_limitations": ["toy recogniser: level sensitivity follows from its feature normalization",
                          "synthetic clips, not real speech"]})
print(f"wrote {len(rows)} rows to {path}")
