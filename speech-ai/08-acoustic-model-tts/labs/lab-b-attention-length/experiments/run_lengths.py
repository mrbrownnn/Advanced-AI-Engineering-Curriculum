"""Lab B: length failures of a TOY attention decoder. No trained model is involved.

    python experiments/run_lengths.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.append(str(LAB / "starter"))   # toy.py is provided in starter/ only
import labkit  # noqa: E402

labkit.use_impl(LAB)
from decoder import decode  # noqa: E402
from monitor import attended_positions, classify, diagonality, length_alarm, length_band, precision_recall  # noqa: E402
from toy import Config, make_sentence, symbol_error_rate  # noqa: E402

SECONDS, KINDS, REPEATS = (2, 5, 8, 11, 14, 20), ("plain", "repetitive"), 20
LABELS = ("ok", "skip", "repeat", "truncated", "babble")


def one(seconds, kind, k, cfg, setting):
    s = make_sentence(seconds, kind, k)
    run = decode(s, cfg, seed=k)
    path = attended_positions(run.alignment)
    ser = symbol_error_rate(s.symbols, s.symbols[path] if path else [])
    return {"setting": setting, "seconds": seconds, "kind": kind, "sentence": k, "symbols": len(s.symbols),
            "natural_frames": int(s.durations.sum()), "frames": run.frames, "capped": run.capped,
            "frames_per_symbol": run.frames / len(s.symbols), "diagonality": diagonality(run.alignment),
            "label": classify(run), "symbol_error_rate": ser}


def show(name, cell):
    share = {lab: sum(r["label"] == lab for r in cell) / len(cell) for lab in LABELS}
    out = {**share, "capped": float(np.mean([r["capped"] for r in cell])),
           "diagonality": float(np.mean([r["diagonality"] for r in cell])),
           "symbol_error_rate": float(np.mean([r["symbol_error_rate"] for r in cell])),
           "length_ratio": float(np.mean([r["frames"] / r["natural_frames"] for r in cell]))}
    print(f"{name:34s}" + " ".join(f"{k} {v:.2f}" for k, v in out.items()))
    return out


rows, table = [], {}
print("default settings")
for kind in KINDS:
    for seconds in SECONDS:
        cell = [one(seconds, kind, k, Config(), "default") for k in range(REPEATS)]
        rows += cell
        table[f"{kind}, {seconds} s"] = show(f"{kind}, {seconds} s", cell)

print("one change at a time, 5 s and 14 s plain sentences")
for name, cfg in {"threshold 0.9": Config(gate_threshold=0.9), "threshold 0.95": Config(gate_threshold=0.95),
                  "cap 2000": Config(max_decoder_steps=2000),
                  "threshold 0.99, cap 2000": Config(gate_threshold=0.99, max_decoder_steps=2000),
                  "content weight 2, cap 2000": Config(content_weight=2.0, max_decoder_steps=2000)}.items():
    for seconds in (5, 14):
        cell = [one(seconds, "plain", k, cfg, name) for k in range(REPEATS // 2)]
        rows += cell
        table[f"{name}, {seconds} s"] = show(f"{name}, {seconds} s", cell)

default = [r for r in rows if r["setting"] == "default"]
trusted = [one(3, "plain", 100 + k, Config(), "calibration") for k in range(60)]
band = length_band([r["frames_per_symbol"] for r in trusted if r["label"] == "ok"])
bad = [r["symbol_error_rate"] > 0.05 for r in default]
alarms = {"length only": [length_alarm(r["frames"], r["symbols"], r["capped"], band) for r in default],
          "alignment label": [r["label"] != "ok" for r in default]}
detect = {k: precision_recall(v, bad) for k, v in alarms.items()}
free = [i for i, r in enumerate(default) if not r["capped"]]
detect.update({f"{k}, uncapped": precision_recall([v[i] for i in free], [bad[i] for i in free])
               for k, v in alarms.items()})
print(f"band {band[0]:.2f}-{band[1]:.2f} frames per symbol; {sum(bad)}/{len(bad)} sentences have more than 5% errors")
for k, (p, r) in detect.items():
    print(f"detector {k:26s} precision {'-' if p is None else format(p, '.2f')}  "
          f"recall {'-' if r is None else format(r, '.2f')}")
print("a duration-based model emits sum(durations) frames: no loop, no cap, every symbol covered by construction")
path = labkit.write_run(LAB, "lengths", rows + trusted, {
    "question": "Do cap hits and non-diagonal alignments concentrate on long and repetitive inputs?",
    "workload": {"configuration": f"toy decoder, {REPEATS} sentences per cell, {SECONDS} s, {KINDS}"},
    "aggregated_metrics": {"cells": table, "band": band, "detectors": {k: list(v) for k, v in detect.items()}},
    "known_limitations": ["hand-set weights, not a checkpoint", "symbol error rate from argmax attention, not from ASR"]})
print(f"wrote {len(rows) + len(trusted)} rows to {path}")
