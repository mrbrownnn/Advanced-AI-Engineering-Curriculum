"""Lab B experiment 1: which decoding scheme meets which control rate, and at what cost?

TIMES ARE SIMULATED from the illustrative constants in simulated.py. They follow from those
assumptions and describe no real model.

    python experiments/run_budget.py
"""
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from latency import max_rate, prefix_tokens, quantile, smallest_chunk  # noqa: E402
from schedule import action_times, run, summary  # noqa: E402
from simulated import ACTION_DIMS, StageTimes, tracking_error  # noqa: E402

CALLS = 600
SLOW, FAST = 0.05, 0.30                 # top speed of the object, m/s
base, rows = StageTimes(), []


def cell(scheme, chunk, hz, mode, times=base, images=1, just_in_time=False, scenario="base"):
    calls = times.sample(scheme, chunk, prefix_tokens(images, 224, 14, 20), CALLS)
    p95 = quantile(calls, 0.95)
    chunks = run(calls, chunk, hz, mode, p95 if just_in_time else None)
    observed, executed = action_times(chunks, chunk, hz)
    row = {"scenario": scenario, "scheme": scheme, "chunk": chunk, "hz": hz,
           "mode": mode + (", late start" if just_in_time else ""),
           "p50_ms": quantile(calls, 0.5) * 1e3, "p95_ms": p95 * 1e3, "max_ms": float(max(calls)) * 1e3,
           "f_max_p95": max_rate(p95, chunk), **summary(chunks, chunk, hz),
           "error_slow_mm": tracking_error(observed, executed, SLOW) * 1e3,
           "error_fast_mm": tracking_error(observed, executed, FAST) * 1e3}
    rows.append({k: v if isinstance(v, (str, int)) else float(v) for k, v in row.items()})
    return row


def show(r):
    print(f"  {r['scheme']:6s} H={r['chunk']:2d} {r['mode']:22s} p95 {r['p95_ms']:6.0f} ms  f_max {r['f_max_p95']:5.1f} Hz"
          f"  rate {r['rate']:5.2f}  late/min {r['late_per_minute']:5.0f}  idle {r['idle_share']:4.0%}"
          f"  age mean {r['mean_age']:.2f} max {r['max_age']:.2f} s"
          f"  error slow {r['error_slow_mm']:5.1f} fast {r['error_fast_mm']:6.1f} mm")


for hz in (5, 8, 10, 20):
    need = smallest_chunk(base.pre_ms / 1e3, base.prefill_ms / 1e3, base.token_ms / 1e3, ACTION_DIMS, hz)
    print(f"CONTROLLER AT {hz} Hz (smallest token chunk on mean times: {need})")
    show(cell("tokens", 1, hz, "overlapped"))
    for chunk in (4, 8, 16):
        show(cell("tokens", chunk, hz, "overlapped"))
    show(cell("tokens", 8, hz, "blocking"))
    for chunk in (4, 8):
        show(cell("head", chunk, hz, "overlapped"))
        show(cell("head", chunk, hz, "overlapped", just_in_time=True))
    show(cell("head", 8, hz, "blocking"))

print("BREAK at 8 Hz: tokens H=8 overlapped, and head H=8 started late")
SCENARIOS = {"base": (base, 1), "second camera": (base, 2),
             "other job in 10% of calls": (replace(base, slow_share=0.1), 1),
             "token time x0.5 (assumed int8 best case)": (replace(base, token_ms=base.token_ms / 2), 1),
             "token time x0.25 (assumed int4 best case)": (replace(base, token_ms=base.token_ms / 4), 1)}
for name, (times, images) in SCENARIOS.items():
    print(f" {name}")
    show(cell("tokens", 8, 8, "overlapped", times, images, scenario=name))
    show(cell("head", 8, 8, "overlapped", times, images, True, scenario=name))

path = labkit.write_run(LAB, "budget", rows, {
    "question": "Which decoding scheme meets the control deadline, and how old are its actions?",
    "workload": {"configuration": f"{CALLS} simulated calls per cell; {base}"},
    "aggregated_metrics": {"cells": rows},
    "known_limitations": ["all times are simulated from illustrative constants",
                          "the tracking policy is ideal: exact position and velocity, known delay",
                          "precision is modelled only as a factor on token time"]})
print(f"wrote {len(rows)} rows to {path}")
