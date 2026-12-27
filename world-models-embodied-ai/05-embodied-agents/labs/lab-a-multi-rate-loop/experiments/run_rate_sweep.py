"""Lab A experiment 1: one factor at a time around the Lesson WM5.1 example. A simulation.

    python experiments/run_rate_sweep.py
"""
import pathlib
import sys
from dataclasses import replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from ledger import fit_line, summarize  # noqa: E402
from sim import run  # noqa: E402
from world import Config  # noqa: E402

BASE = Config(jitter=0.05, lead_ms=390)
SEEDS = range(3)


def latency(ms, **kw):
    # Keep the chunk long enough to cover the wait, so that only age changes.
    return dict(infer_ms=ms, lead_ms=ms + 90, chunk_len=max(25, (ms + 90) // 20 + 5), **kw)


CELLS = {"baseline": {}}
for motion in ("conveyor", "weave"):
    for policy in ("static", "extrapolate"):
        for ms in (50, 100, 200, 300, 600, 900, 1400):
            CELLS[f"latency {ms} ms, {motion}, {policy}"] = latency(ms, motion=motion, policy=policy)
CELLS |= {f"chunk {h}": dict(chunk_len=h) for h in (5, 10, 20, 50, 100)}
CELLS |= {f"chunk {h}, extrapolate": dict(chunk_len=h, policy="extrapolate") for h in (5, 10, 20, 50, 100)}
CELLS |= {f"action {hz} Hz, same chunk seconds": dict(action_hz=hz, chunk_len=hz // 2) for hz in (10, 20, 100)}
CELLS |= {f"controller {hz} Hz": dict(control_hz=hz) for hz in (50, 100, 1000)}
CELLS |= {f"target {v} m/s": dict(speed=v) for v in (0.05, 0.1, 0.4)}
CELLS |= {"fast tracker": dict(tracker=True), "fast tracker, weave": dict(tracker=True, motion="weave")}

rows, table = [], {}
for name, change in CELLS.items():
    runs = []
    for seed in SEEDS:
        cfg = replace(BASE, seed=seed, **change)
        log = run(cfg)
        runs.append(summarize([c for _, c in log.applied], log.errors, cfg.action_hz))
        rows.append({"cell": name, "seed": seed, **runs[-1]})
    table[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    t = table[name]
    print(f"{name:42s} age mean {t['age_mean_s']:.3f} max {t['age_max_s']:.3f} s  gap {t['gap_s']:5.2f} s  "
          f"rms error {1000 * t['rms_error_m']:6.1f} mm")

fits = {}
for motion in ("conveyor", "weave"):
    for policy in ("static", "extrapolate"):
        cells = [t for n, t in table.items() if n.startswith("latency") and n.endswith(f"{motion}, {policy}")]
        slope, intercept, r2 = fit_line([c["age_mean_s"] for c in cells], [c["rms_error_m"] for c in cells])
        fits[f"{motion}, {policy}"] = {"slope_m_per_s": slope, "intercept_m": intercept, "r2": r2}
        print(f"error against mean age, {motion}, {policy}: slope {slope:.3f} m/s, "
              f"intercept {1000 * intercept:.1f} mm, R^2 {r2:.3f}")
path = labkit.write_run(LAB, "rate-sweep", rows, {
    "question": "Does tracking error grow linearly with command age, and which loop is worth changing?",
    "workload": {"configuration": f"one axis, {len(SEEDS)} seeds of {BASE.duration_s} s per cell, base {BASE}"},
    "aggregated_metrics": {"cells": table, "fits": fits},
    "known_limitations": ["simulation with illustrative latencies", "one factor at a time, no interactions",
                          "the static policy makes error proportional to age on a conveyor by construction"]})
print(f"wrote {len(rows)} rows to {path}")
