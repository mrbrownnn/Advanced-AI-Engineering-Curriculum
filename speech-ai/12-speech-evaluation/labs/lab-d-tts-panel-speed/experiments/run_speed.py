"""Lab D experiment 2: RTFx and latency percentiles of a simulated TTS server.

Uses starter/bugged_loadtest.py. Repair it first. ALL TIMES ARE SIMULATED from assumed costs.

    python experiments/run_speed.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-wer-harness")
from bugged_loadtest import BASE_S, PER_AUDIO_S, poisson_arrivals, run  # noqa: E402
from speed import latency_summary, rtfx, session_exposure  # noqa: E402

N, TIMEOUT = 3000, 10.0
rows = []


def show(x):
    return " none" if x is None else f"{x:5.2f}"


for load in (0.5, 2.0, 2.7, 6.0):
    arrivals, audio = poisson_arrivals(load, N, seed=1)
    for name, batch, window in (("batch 1", 1, 0.0), ("batch 32, no window", 32, 0.0), ("batch 32, 2 s window", 32, 2.0)):
        r = run(arrivals, audio, batch, window, TIMEOUT)
        s = latency_summary([x.latency_s for x in r.served])
        span = max(x.finish_s for x in r.served) - r.served[0].arrival_s
        row = {"load_per_s": load, "config": name, "rtfx": rtfx(r.audio_s, r.busy_s), "utilization": r.busy_s / span,
               "mean_batch": sum(x.batch for x in r.served) / N, **s}
        rows.append(row)
        print(f"load {load:3.1f}/s  {name:21s} RTFx {row['rtfx']:5.1f}  busy {row['utilization']:4.0%}  batch seen by a request "
              f"{row['mean_batch']:4.1f}  p50 {show(s['p50'])}  p95 {show(s['p95'])}  p99 {show(s['p99'])} s  "
              f"n {s['n']}  timeouts {s['timeouts']}")
print(f"a 30-turn session meets at least one p99 turn with probability {session_exposure(0.99, 30):.3f}, if turns are independent")
for row in rows:                                   # YAML and JSON have no portable infinity
    row.update({k: "timeout" for k in ("p50", "p95", "p99") if row[k] == float("inf")})
path = labkit.write_run(LAB, "speed", rows, {
    "question": "Does the configuration with the best RTFx also have the best latency?",
    "workload": {"configuration": f"{N} Poisson arrivals, 2-8 s of audio each, one worker, batch cost {BASE_S} + "
                                  f"{PER_AUDIO_S} s per audio second, timeout {TIMEOUT} s"},
    "aggregated_metrics": {"cells": rows},
    "confidence": {"method": "none; one seeded run per cell", "confidence_level": None, "intervals": {}},
    "known_limitations": ["simulated server and assumed costs", "timed-out work is still computed by the server"]})
print(f"wrote {len(rows)} rows to {path}")
