"""Lab B experiment 2: does a dither constant survive a change of scale, and which frames move?

    python experiments/run_feature_dither.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from features import FLOOR, difference_by_level, frame_dbfs, log_mel  # noqa: E402
from signals import to_int16, utterance  # noqa: E402

EDGES = [-201, -100, -90, -80, -70, -60, -50, -40, -30, -10]
SEEDS = 5


def clip(seed):
    """Speech-like audio at five levels, room noise at three levels, and digital silence, as int16."""
    rng = np.random.default_rng(seed)
    parts = [utterance(rng, syllables=4, level_db=lv, noise_db=lv - 40)[0] for lv in (-20, -30, -40, -50, -60)]
    parts += [10 ** (lv / 20) * rng.standard_normal(8000) for lv in (-75, -85, -95)]
    return to_int16(np.concatenate([*parts, np.zeros(8000)]))


rows, tables, floors = [], {}, {}
SETUPS = {"float, dither 1/32768": (1.0, 1 / 32768), "float, dither 1.0": (1.0, 1.0),
          "int16, dither 1.0": (32768.0, 1.0)}
for name, (scale, dither) in SETUPS.items():
    collected, n_floor = [], [0, 0, 0]
    for seed in range(SEEDS):
        x = clip(seed) / 32768 * scale
        off, f_off = log_mel(x)
        on, f_on = log_mel(x, dither, np.random.default_rng(1000 + seed))
        level = frame_dbfs(x, scale)
        n_floor = [n_floor[0] + f_off, n_floor[1] + f_on, n_floor[2] + len(level)]
        for r in difference_by_level(off, on, level, EDGES):
            collected.append({"setup": name, "seed": seed, **r})
    rows += collected
    floors[name] = {"floored_frames_dither_off": n_floor[0], "floored_frames_dither_on": n_floor[1],
                    "frames": n_floor[2]}
    print(f"\n{name}: frames with a floored bin, dither off {n_floor[0]}, on {n_floor[1]}, of {n_floor[2]}")
    tables[name] = {}
    for lo, hi in zip(EDGES, EDGES[1:]):
        hit = [r for r in collected if r["low"] == lo and r["frames"]]
        if hit:
            count = sum(r["frames"] for r in hit)
            l2 = sum(r["l2"] * r["frames"] for r in hit) / count
            tables[name][f"{lo}..{hi}"] = {"frames": count, "l2": l2}
            print(f"  frame RMS {lo:5d} to {hi:4d} dBFS  {count:5d} frames  mean L2 {l2:7.3f}")

x = clip(0)
as_float, as_int = x / 32768, x.astype(float)
f, _ = log_mel(as_float)
i, _ = log_mel(as_int)
not_floored = (f > np.log(FLOOR) + 1e-9) & (i > np.log(FLOOR) + 1e-9)
offset = (i - f)[not_floored]
print(f"\nint16 features minus float features, dither off: {offset.min():.4f} to {offset.max():.4f} where neither "
      f"is floored (2 ln 32768 = {2 * np.log(32768):.4f})")
ref, _ = log_mel(as_float, 1 / 32768, np.random.default_rng(1))
bad, _ = log_mel(as_float, 1.0, np.random.default_rng(1))
corr = {"dither 1/32768": float(np.corrcoef(f.ravel(), ref.ravel())[0, 1]),
        "dither 1.0": float(np.corrcoef(f.ravel(), bad.ravel())[0, 1])}
print(f"correlation with the undithered features: {corr}")

path = labkit.write_run(LAB, "feature-dither", rows, {
    "question": "Do features with and without dither differ mainly in near-silent frames?",
    "workload": {"configuration": f"{SEEDS} synthetic int16 clips with known levels"},
    "aggregated_metrics": {"l2_by_level": tables, "floors": floors, "correlation_with_undithered": corr},
    "known_limitations": ["teaching extractor, not Kaldi or torchaudio", "synthetic audio",
                          "feature distance is not an effect on a model"]})
print(f"wrote {len(rows)} rows to {path}")
