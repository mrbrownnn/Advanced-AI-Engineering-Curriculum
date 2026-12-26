"""Lab C experiment 2: link bandwidth, GPU split, length cap, and rare pushes. One factor at a time.

    python experiments/run_controls.py
"""
import pathlib
import sys
from dataclasses import replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from simulator import run_async, run_sync, staleness  # noqa: E402
from world import HARD_LIMIT, Config, draw_lengths, window_metrics  # noqa: E402

BASE, STEPS, WARMUP, SEEDS, SIGMA = Config(), 45, 5, 5, 1.2
SYSTEMS = ("sync colocated", "sync disaggregated", "async eta=2")
rows, summary = [], {}


def measure(label, cfg, sigma=SIGMA, cap=None, systems=SYSTEMS):
    for name in systems:
        runs = []
        for seed in range(SEEDS):
            lengths = draw_lengths(cfg.batch * (STEPS + 10), sigma, seed)
            if cap:
                lengths = np.minimum(lengths, cap)
            run = run_async(cfg, lengths, STEPS, int(name.split("=")[1])) if name.startswith("async") else run_sync(cfg, lengths, STEPS, name.split()[1])
            m = window_metrics(run, WARMUP, cap)
            lag = [sum(staleness(t)) for t in run.trajectories if (t.consumed_by or 0) >= WARMUP]
            m |= {"lag_mean": float(np.mean(lag)), "lag_max": max(lag),
                  "first_batch_mean_length": float(np.mean([t.length for t in run.trajectories if t.consumed_by == 0]))}
            runs.append(m)
            rows.append({"setting": label, "system": name, "seed": seed, **m})
        s = summary[f"{label} / {name}"] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print(f"{label:28s} {name:19s} {s['seconds_per_update']:7.1f} s/update  samples/s {s['samples_per_s']:.3f}  "
              f"trainer {s['trainer_busy']:.2f}  rollout {s['rollout_busy']:.2f}  lag {s['lag_mean']:.2f}  "
              f"truncated {s['truncated']:.3f}  mean length {s['mean_length_used']:.0f}")


for gbit in (400, 25, 1, 0.25):
    measure(f"link {gbit} Gb/s", replace(BASE, link_bandwidth=gbit * 1e9 / 8))
for split in (4, 8, 12, 14):
    measure(f"{split} of 16 GPUs roll out", replace(BASE, rollout_gpus=split), systems=SYSTEMS[1:])
measure("trainer is the bottleneck", replace(BASE, rollout_gpus=12), systems=[f"async eta={e}" for e in (0, 1, 2, 4, 8)])
for cap in (HARD_LIMIT, 16384, 8192, 4096):
    measure(f"cap {cap}", BASE, cap=cap)
for every in (1, 4):
    measure(f"push every {every}", replace(BASE, sync_every=every, link_bandwidth=1e9 / 8), systems=SYSTEMS[1:])
path = labkit.write_run(LAB, "controls", rows, {
    "question": "Which placement wins as the link, the GPU split, the length cap, and the push interval change?",
    "workload": {"configuration": f"{BASE}, heavy tail (sigma {SIGMA}), {STEPS} updates, {SEEDS} seeds"},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated times from assumed rates", "a truncated response keeps its place in the batch with weight 0",
                          "update time does not shrink when responses are cut", "says nothing about learning quality"]})
print(f"wrote {len(rows)} rows to {path}")
