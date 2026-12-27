"""Lab A experiment 2: latency spikes and dropped frames, with and without a watchdog.

    python experiments/run_spikes.py
"""
import pathlib
import sys
from dataclasses import replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_stream import FleetStream  # noqa: E402
from ledger import summarize  # noqa: E402
from sim import run  # noqa: E402
from stream import ActionStream  # noqa: E402
from world import Config  # noqa: E402

BASE = Config(jitter=0.05, lead_ms=390, duration_s=40)
FAULTS = {"none": {}, "10% spikes x2": dict(spike_prob=0.1, spike_factor=2.0),
          "10% spikes x10": dict(spike_prob=0.1, spike_factor=10.0), "20% dropped frames": dict(drop_prob=0.2)}
LIMIT = 1.0                # seconds; the declared maximum command age
SEEDS = range(3)

rows, table = [], {}
for fault, change in FAULTS.items():
    for policy in ("static", "extrapolate"):
        for guard, limit, cls in (("no watchdog", float("inf"), ActionStream), ("watchdog", LIMIT, ActionStream),
                                  ("fleet stream", LIMIT, FleetStream)):
            runs = []
            for seed in SEEDS:
                cfg = replace(BASE, seed=seed, policy=policy, max_age_s=limit, **change)
                log = run(cfg, cls)
                t_obs = {i: t for i, t, _ in log.chunks}
                s = summarize([c for _, c in log.applied], log.errors, cfg.action_hz)
                # Rebuilt from the event log, not taken from the stream's own report.
                s["stale_motion_s"] = sum(t - t_obs[c.chunk_id] > LIMIT + 1e-9 for t, c in log.applied
                                          if c.status in ("run", "hold")) / cfg.action_hz
                s["worst_error_m"] = float(np.max(np.abs(log.errors)))
                runs.append(s)
                rows.append({"fault": fault, "policy": policy, "guard": guard, "seed": seed, **s})
            key = f"{fault} / {policy} / {guard}"
            t = table[key] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            print(f"{key:48s} reported max age {t['age_max_s']:.2f} s  stale motion {t['stale_motion_s']:5.2f} s  "
                  f"gap {t['gap_s']:5.2f} s  stops {t['watchdog_stops']:4.1f} ({t['stopped_s']:5.2f} s)  "
                  f"rms {1000 * t['rms_error_m']:6.1f} mm  worst {1000 * t['worst_error_m']:6.1f} mm")
path = labkit.write_run(LAB, "spikes", rows, {
    "question": "When the planner is late, does the robot hold, stop, or keep executing old actions?",
    "workload": {"configuration": f"{len(SEEDS)} seeds of {BASE.duration_s} s per cell, age limit {LIMIT} s"},
    "aggregated_metrics": {"cells": table},
    "known_limitations": ["simulation with illustrative latencies", "spikes are independent; real ones cluster"]})
print(f"wrote {len(rows)} rows to {path}")
