"""Lab C experiment 1: what does a staleness bound buy, and what does it cost?

Three length distributions with the same target mean: equal, moderate tail, heavy tail.

    python experiments/run_staleness.py
"""
import pathlib
import sys
from collections import Counter

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from accounting import gen_seconds, slot_utilization, step_table, sync_seconds  # noqa: E402
from simulator import run_async, run_sync, staleness  # noqa: E402
from world import Config, draw_lengths, window_metrics  # noqa: E402

CFG, STEPS, WARMUP, SEEDS, TOLERANCE = Config(), 45, 5, 5, 0.05
rows, summary, fractions = [], {}, {}
for tail, sigma in (("equal", 0.0), ("moderate", 0.6), ("heavy", 1.2)):
    for name in ("sync colocated", "sync disaggregated", *(f"async eta={e}" for e in (0, 1, 2, 4, 8))):
        runs = []
        for seed in range(SEEDS):
            lengths = draw_lengths(CFG.batch * (STEPS + 10), sigma, seed)
            run = run_async(CFG, lengths, STEPS, int(name.split("=")[1])) if "=" in name \
                else run_sync(CFG, lengths, STEPS, name.split()[1])
            m = window_metrics(run, WARMUP)
            used = [t for t in run.trajectories if (t.consumed_by or 0) >= WARMUP]
            split = [staleness(t) for t in used]
            lag = [g + w for g, w in split]
            m |= {"lag_mean": float(np.mean(lag)), "lag_max": max(lag), "generation_staleness": float(np.mean(split, axis=0)[0]),
                  "waiting_staleness": float(np.mean(split, axis=0)[1])}
            if "=" in name:
                m["share_above_eta"] = float(np.mean([x > int(name.split("=")[1]) for x in lag]))
            runs.append(m)
            rows.append({"tail": tail, "system": name, "seed": seed, **m,
                         "lag_histogram": {str(k): v for k, v in sorted(Counter(lag).items())}})
            if name.startswith("sync"):     # the closed form that gives every response its own slot
                colocated = name.endswith("colocated")
                groups = lengths[:CFG.batch * STEPS].reshape(STEPS, -1)
                train = CFG.train_gpu_seconds / (CFG.gpus if colocated else CFG.gpus - CFG.rollout_gpus)
                push = sync_seconds(CFG.model_bytes, CFG.local_bandwidth if colocated else CFG.link_bandwidth)
                gen = float(np.mean([gen_seconds(g, CFG.rate) for g in groups]))
                predicted = step_table({"gen": gen, "update": train, "sync": push})["fraction"]["gen"]
                measured = 1 - sum(u.pushed - u.start for u in run.updates) / run.updates[-1].pushed
                fractions.setdefault(f"{tail} / {name}", []).append(
                    (predicted, measured, float(np.mean([slot_utilization(g) for g in groups]))))
        key = f"{tail} / {name}"
        summary[key] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        s = summary[key]
        print(f"{key:30s} {s['seconds_per_update']:7.1f} s/update  trainer {s['trainer_busy']:.2f}  rollout {s['rollout_busy']:.2f}  "
              f"lag mean {s['lag_mean']:.2f} max {s['lag_max']:.0f} (gen {s['generation_staleness']:.2f}, wait {s['waiting_staleness']:.2f})"
              + (f"  above eta {s['share_above_eta']:.3f}" if "share_above_eta" in s else ""))
closed = {}
for key, vals in fractions.items():
    p, m, u = np.mean(vals, axis=0)
    closed[key] = {"predicted": float(p), "simulated": float(m), "slot_utilization": float(u), "within_tolerance": bool(abs(p - m) <= TOLERANCE)}
    print(f"rollout fraction {key:30s} closed form {p:.3f}  simulated {m:.3f}  U {u:.3f}  within {TOLERANCE}: {abs(p - m) <= TOLERANCE}")
path = labkit.write_run(LAB, "staleness", rows, {
    "question": "How do trainer utilization and consumed-sample lag change with the staleness bound?",
    "workload": {"configuration": f"{CFG}, {STEPS} updates, first {WARMUP} dropped, {SEEDS} seeds, mean length 3000"},
    "aggregated_metrics": {"systems": summary, "rollout_fraction": closed},
    "confidence": {"method": "mean over seeds; per-seed rows in raw data", "confidence_level": None, "intervals": {}},
    "known_limitations": ["simulated times from assumed rates", "constant decode rate and constant update time",
                          "says nothing about learning quality"]})
print(f"wrote {len(rows)} rows to {path}")
