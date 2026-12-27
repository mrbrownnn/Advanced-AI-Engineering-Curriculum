"""Lab A experiment 1: window geometry and token ids. Exact arithmetic, no model.

    python experiments/run_ids.py
"""
import pathlib
import sys
from dataclasses import fields

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402
from geometry import SAMPLE_RATE, check_features, pad_or_trim, plan_windows  # noqa: E402
from tokens import build_prefix, build_table, parse_segments, timestamp_id  # noqa: E402
from toy_checkpoint import language_codes, log_mel  # noqa: E402

rows = []
for seconds in (2, 5, 12.6, 30.01):
    n = round(seconds * SAMPLE_RATE)
    for bins in (80, 128):
        for w in plan_windows(n):
            mel = log_mel(pad_or_trim(np.zeros(w.real_samples)), bins)
            check_features(mel, bins)
            rows.append({"part": "geometry", "clip_s": seconds, "n_mels": bins, "start": w.start,
                         "mel_shape": list(mel.shape), "real_positions": w.real_positions,
                         "padding_fraction": w.padding_fraction})
            print(f"{seconds:6} s, {bins:3} bins, window at {w.start:6}: mel {mel.shape}, "
                  f"{w.real_positions:4} real positions, padding {w.padding_fraction:.4f}")

old, new = build_table(language_codes(99)), build_table(language_codes(100))
shift = {}
for f in fields(old):
    if f.name != "languages":
        a, b = getattr(old, f.name), getattr(new, f.name)
        shift[f.name] = b - a
        rows.append({"part": "ids", "name": f.name, "L99": a, "L100": b})
        print(f"{f.name:16s} {a:6} {b:6}  shift {b - a}")
moved = {c for c in old.languages if new.languages[c] != old.languages[c]}
print(f"languages whose id moved: {len(moved)}; prefixes {build_prefix(old, 'en')} {build_prefix(new, 'en')}")

wrong = []
for seconds in (0.0, 0.02, 2.48, 15.0, 30.0):
    ids = [timestamp_id(new, 0.0), 1, timestamp_id(new, seconds), new.eot]
    got = parse_segments(ids, old.timestamp_begin, new.eot)
    wrong.append({"true_end": seconds, "parsed": [[s.start, s.end] for s in got]})
    print(f"id from the other checkpoint: true 0.00-{seconds:.2f}, parsed {wrong[-1]['parsed']}")
rows += [{"part": "hard_coded_id", **w} for w in wrong]
path = labkit.write_run(LAB, "ids", rows, {
    "question": "Which ids move between a 99-language and a 100-language checkpoint, and by how much?",
    "workload": {"configuration": "50,257 BPE ranks; exact arithmetic"},
    "aggregated_metrics": {"id_shift": shift, "languages_moved": len(moved)},
    "known_limitations": ["ids derived from the order in Lesson 6.2; confirm on the loaded tokenizer"]})
print(f"wrote {len(rows)} rows to {path}")
