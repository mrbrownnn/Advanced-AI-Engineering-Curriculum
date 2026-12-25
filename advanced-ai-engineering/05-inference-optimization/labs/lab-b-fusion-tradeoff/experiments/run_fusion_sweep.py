"""Lab B experiment: (1) ledger sweep on the toy machine, (2) real NumPy timings on this CPU.

Part 1 counts what your kernels do and prices it with ASSUMED device numbers (DEVICE).
Any win or loss there follows from those assumptions. Part 2 is a measurement, but of
cache blocking in NumPy, not of a GPU kernel. Keep the two apart in your report.

    python experiments/run_fusion_sweep.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from kernels import run_fused, run_unfused  # noqa: E402
from ledger import Device, Plan, break_even_calls, decide, ledger  # noqa: E402
from machine import Buffer, Machine  # noqa: E402

# Assumptions, chosen before any run. launch_us and bandwidth are the Lesson 5.2 values.
DEVICE = Device(launch_us=8, bandwidth_gb_s=400, compile_us=50_000, register_bytes=4096, slots=256, wave_us=0.5)
LIVE_VALUES = {"unfused": 2, "fused": 3}   # assumed peak live values per lane
MIN_SAVING = 0.05
PAIRS = 25


def simulate():
    rows = []
    for n in (100, 4096, 4097, 65_536):
        for block in (64, 256, 512, 2048):
            for stride in (1, 4):
                plans = {}
                for arm, fn in (("unfused", run_unfused), ("fused", run_fused)):
                    x = Buffer(np.ones((n - 1) * stride + 1, np.float32), stride)
                    y = Buffer(np.zeros((n - 1) * stride + 1, np.float32), stride)
                    m = Machine()
                    fn(m, x, y, 0.5, block)
                    # The separate kernels are treated as a precompiled library: no compile cost.
                    plans[arm] = Plan(m.launches, m.line_bytes, m.instances,
                                      LIVE_VALUES[arm] * block * 4, m.compiles if arm == "fused" else 0)
                    rows.append({"part": "ledger", "arm": arm, "n": n, "block": block, "stride": stride,
                                 "launches": m.launches, "instances": m.instances, "compiles": m.compiles,
                                 "useful_bytes": m.useful_bytes, "line_bytes": m.line_bytes,
                                 "idle_lanes": m.lanes - n * m.launches,
                                 "cold_us": ledger(plans[arm], DEVICE, 1),
                                 "warm_us": ledger(plans[arm], DEVICE, 10**9)})
                a, b = rows[-2]["warm_us"], rows[-1]["warm_us"]
                rows[-1]["break_even_calls"] = break_even_calls(plans["unfused"], plans["fused"], DEVICE)
                print(f"ledger n={n:6d} block={block:4d} stride={stride}: warm {a['total']:8.2f} -> {b['total']:8.2f} us "
                      f"(spill {a['spill']:.2f} -> {b['spill']:.2f}), break-even {rows[-1]['break_even_calls']} calls")
    return rows


def silu_into(t, out, s):
    """out = silu(t) with no allocation; s is scratch of the same size."""
    np.multiply(t, 0.5, out=s)
    np.tanh(s, out=s)
    np.add(s, 1.0, out=s)
    np.multiply(s, 0.5, out=s)
    np.multiply(t, s, out=out)


def eager(x, b, out, t, s, block):
    u = x + b
    out[:] = u * (0.5 * (1.0 + np.tanh(0.5 * u)))


def preallocated(x, b, out, t, s, block):
    np.add(x, b, out=t)
    silu_into(t, out, s)


def fused_blocks(x, b, out, t, s, block):
    for i in range(0, len(x), block):
        xs = x[i:i + block]
        tb, sb = t[:len(xs)], s[:len(xs)]
        np.add(xs, b, out=tb)
        silu_into(tb, out[i:i + block], sb)


def measure(clock=time.perf_counter):
    rows, rng = [], np.random.default_rng(5)
    arms = {"eager": eager, "preallocated": preallocated, "fused": fused_blocks}
    for n in (1000, 65_536, 65_537, 2_000_000):
        x = rng.normal(size=n).astype(np.float32)
        out, t, s = np.empty_like(x), np.empty_like(x), np.empty_like(x)
        for block in (256, 8192):
            us, cold = {a: [] for a in arms}, {}
            for rep in range(PAIRS + 1):
                for a in rng.permutation(list(arms)):   # random order inside each block of three
                    t0 = clock()
                    arms[a](x, np.float32(0.5), out, t, s, block)
                    dt = (clock() - t0) * 1e6
                    if rep == 0:
                        cold[a] = dt
                    else:
                        us[a].append(dt)
            med = {a: float(np.median(v)) for a, v in us.items()}
            row = {"part": "numpy_cpu", "n": n, "block": block, "first_call_us": cold, "median_us": med, "all_us": us,
                   "fused_vs_eager": decide(us["eager"], us["fused"], MIN_SAVING),
                   "fused_vs_preallocated": decide(us["preallocated"], us["fused"], MIN_SAVING)}
            rows.append(row)
            print(f"NumPy n={n:8d} block={block:5d}: eager {med['eager']:9.1f}  preallocated {med['preallocated']:9.1f}  "
                  f"fused {med['fused']:9.1f} us  vs eager: {row['fused_vs_eager']}, "
                  f"vs preallocated: {row['fused_vs_preallocated']}")
    return rows


sim, real = simulate(), measure()
fused_rows = [r for r in sim if r["arm"] == "fused"]
warm_losses = [f"n={r['n']} block={r['block']} stride={r['stride']}" for r, u in
               zip(fused_rows, [r for r in sim if r["arm"] == "unfused"])
               if r["warm_us"]["total"] >= u["warm_us"]["total"]]
path = labkit.write_run(LAB, "fusion-sweep", sim + real, {
    "question": "Where does fusing two kernels help, and which cost term reverses it?",
    "workload": {"configuration": f"y = silu(x + b), float32; ledger on assumed {DEVICE}; {PAIRS} NumPy pairs"},
    "aggregated_metrics": {
        "ledger_cells": len(fused_rows), "ledger_warm_losses": warm_losses,
        "numpy_vs_preallocated": {f"n={r['n']} block={r['block']}": r["fused_vs_preallocated"] for r in real}},
    "confidence": {"method": "paired bootstrap of the median saving", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["ledger outcomes follow from assumed device numbers and live-value counts",
                          "NumPy timings are cache blocking on one CPU, not a GPU kernel",
                          "no compiler-generated baseline here; see the GPU extension"],
})
print(f"ledger: fused loses warm in {len(warm_losses)}/{len(fused_rows)} cells: {warm_losses}")
print(f"wrote {len(sim) + len(real)} rows to {path}")
