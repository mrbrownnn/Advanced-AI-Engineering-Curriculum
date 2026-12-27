"""Lab E experiment 2: chunk parity, streaming reset, timestamp map, and step time.

    python experiments/run_parity.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-vq-rvq-fsq")
from bugged_stream import DIM, HOP as OUT_HOP, StreamDecoder  # noqa: E402
from frames import boundary_distance, chunked_encode, frame_index, mismatch_by_distance, step_counts  # noqa: E402
from synth import FS, corpus  # noqa: E402
from wave_codec import HOP, ToyWaveCodec  # noqa: E402

rows, summary = [], {"parity": {}, "reset": {}, "timestamps": {}, "steps": {}}
train, test = corpus("clean", 24, seconds=3, seed=1), corpus("clean", 6, seconds=30, seed=2)
# Loudness changes slowly inside a file, as it does in real recordings.
swell = lambda u: u.wave * (0.55 + 0.45 * np.sin(2 * np.pi * np.arange(len(u.wave)) / FS / 11 + u.uid))
LAST = 4
for normalise in (False, True):
    codec = ToyWaveCodec([u.wave for u in train], normalise=normalise)
    for window_s in (0.5, 1, 2, 5):
        tables, share = [], []
        for u in test:
            wave = swell(u)
            whole, parts = codec.encode(wave), chunked_encode(codec.encode, wave, int(window_s * FS), HOP)
            distance = boundary_distance(len(whole), int(window_s * FS / HOP))
            tables.append(mismatch_by_distance(whole, parts, distance, LAST))
            share.append(float((whole != parts).mean()))
            rows.append({"part": "parity", "normalise": normalise, "window_s": window_s, "file": u.uid,
                         "mismatch": tables[-1].tolist(), "overall": share[-1]})
        table = np.mean(tables, 0)
        name = f"{'loudness per call' if normalise else 'no loudness step'}, window {window_s} s"
        summary["parity"][name] = {"overall": float(np.mean(share)), "by_distance_and_level": table.tolist()}
        print(f"{name:32s} overall {np.mean(share):.3f} | any-level mean at distance 0..{LAST}+ "
              + " ".join(f"{v:.3f}" for v in table.mean(1)) + " | at distance 0, by level " + " ".join(f"{v:.2f}" for v in table[0]))

rng = np.random.default_rng(0)
first, second = rng.normal(size=(60, DIM)), rng.normal(size=(60, DIM))
clean = StreamDecoder()
want = np.concatenate([clean.step(second), clean.finish()])
for ended in ("finished", "interrupted"):
    for policy in ("all", "filters", "none"):
        dec = StreamDecoder()
        dec.step(first)
        if ended == "finished":
            dec.finish()
        if policy != "none":
            dec.reset(policy)
        got = np.concatenate([dec.step(second), dec.finish()])
        n = min(len(got), len(want))
        error = np.abs(got[:n] - want[:n]).reshape(-1, OUT_HOP).max(1)
        entry = {"extra_frames": (len(got) - len(want)) // OUT_HOP, "wrong_frames": int((error > 1e-9).sum()),
                 "relative_error": float(np.sqrt(np.mean((got[:n] - want[:n]) ** 2) / np.mean(want ** 2)))}
        summary["reset"][f"{ended}, reset {policy}"] = entry
        rows.append({"part": "reset", "ended": ended, "policy": policy, **entry})
        print(f"previous utterance {ended:11s} reset {policy:8s}: {entry['wrong_frames']:2d} of 60 frames wrong, "
              f"relative error {entry['relative_error']:.3f}, extra frames {entry['extra_frames']}")

for seconds in (1, 10, 30, 60, 300):
    exact, rounded = frame_index(seconds, 44_100, 512), int(seconds * 86)
    summary["timestamps"][str(seconds)] = {"exact": exact, "with_86_hz": rounded, "error_ms": (exact - rounded) * 512 / 44.1}
    rows.append({"part": "timestamps", "seconds": seconds, "exact": exact, "with_86_hz": rounded})
    print(f"t = {seconds:3d} s: frame {exact}, with 86 Hz {rounded}: {exact - rounded} frames = {(exact - rounded) * 512 / 44.1:.0f} ms early")

# A toy autoregressive model: one wide backbone step per frame, one narrow step per level.
# These are real wall times of small matrix products on this CPU, not of a speech model.
wide, narrow = (rng.normal(size=(4, n, n)).astype(np.float32) / np.sqrt(n) for n in (768, 128))


def run_steps(backbone_steps, depth_steps_per_frame):
    h, g = np.ones(768, np.float32), np.ones(128, np.float32)
    start = time.perf_counter()
    for _ in range(backbone_steps):
        for w in wide:
            h = np.tanh(w @ h)
        for _ in range(depth_steps_per_frame):
            for w in narrow:
                g = np.tanh(w @ g)
    return time.perf_counter() - start


SECONDS = 8
CASES = {"50 Hz x 3": (50, 3), "12.5 Hz x 8": (12.5, 8), "5 Hz x 32": (5, 32)}
timed = {name: [] for case in CASES for name in (f"{case}, frame steps", f"{case}, flat steps")}
for repeat in range(9):
    for case, (rate, levels) in CASES.items():
        n = step_counts(rate, levels, SECONDS)
        timed[f"{case}, frame steps"].append(run_steps(round(n["frame"]), levels))
        timed[f"{case}, flat steps"].append(run_steps(round(n["flat"]), 0))
for name, values in timed.items():
    rate, levels = CASES[name.split(",")[0]]
    n = step_counts(rate, levels, SECONDS)
    entry = {"tokens": n["flat"], "backbone_steps": n["flat"] if "flat" in name else n["frame"],
             "median_ms": 1e3 * float(np.median(values)), "min_ms": 1e3 * min(values), "max_ms": 1e3 * max(values)}
    summary["steps"][name] = entry
    rows += [{"part": "steps", "case": name, "seconds": v} for v in values]
    print(f"{name:26s} {entry['tokens']:5.0f} tokens, {entry['backbone_steps']:5.0f} backbone steps: median {entry['median_ms']:.2f} ms "
          f"[{entry['min_ms']:.2f}, {entry['max_ms']:.2f}] for {SECONDS} s of audio")
path = labkit.write_run(LAB, "parity", rows, {
    "question": "Where do chunked codes differ, what does a partial reset leave behind, and what sets generation time?",
    "workload": {"configuration": "toy 50 Hz wave encoder on six 30 s files; toy streaming decoder; toy AR steps"},
    "aggregated_metrics": summary,
    "confidence": {"method": "median and range of 9 interleaved repeats, step times only", "confidence_level": None, "intervals": "steps"},
    "known_limitations": ["toy codec and decoder, not DAC or Mimi", "step times are NumPy products on a CPU, without attention or caches"]})
print(f"wrote {len(rows)} rows to {path}")
