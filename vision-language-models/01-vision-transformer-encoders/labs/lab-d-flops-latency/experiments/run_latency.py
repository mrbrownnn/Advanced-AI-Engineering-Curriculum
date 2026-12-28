"""Lab D: predicted FLOPs against measured time on your CPU, one thread.

    python experiments/run_latency.py
"""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
from cost import (attention_share, crossover, encoder_flops, find_mixed_conditions, summarize, time_exponents,  # noqa: E402
                  time_runs)
from encoders import DEPTH, DIM, HEADS, PATCH, backend, build, image  # noqa: E402
from peakmem import PeakMemory  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

SIDES = (2, 4, 8, 14, 24, 32, 44)
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
raw = []


def measure(name, side, attention="math", dtype="fp32", batch=1, repeats=20):
    """One condition. The very first call is kept apart as `cold_s`."""
    model, x = build(name, DTYPES[dtype]), image(side, batch, DTYPES[dtype])
    with backend(attention):
        cold = time_runs(lambda: model(x), 1, 0)[0]
        times = time_runs(lambda: model(x), repeats, 2)
        with PeakMemory() as mem:
            model(x)
        with FlopCounterMode(display=False) as counter:
            model(x)
    row = {"encoder": name, "n": side * side, "backend": attention, "dtype": dtype, "batch": batch,
           "threads": torch.get_num_threads(), "cold_s": cold, "times_s": times, **summarize(times),
           "peak_bytes": mem.peak,
           "flops": batch * encoder_flops(side * side, DIM, DEPTH) if name == "plain" else counter.get_total_flops()}
    raw.append(row)
    return row


def show(r):
    print(f"  N {r['n']:5d}  {r['flops'] / 1e9:8.3f} GFLOP  {1000 * r['median']:8.2f} ms (iqr {1000 * r['iqr']:6.2f})  "
          f"{r['flops'] / r['median'] / 1e9:6.1f} GFLOP/s  peak {r['peak_bytes'] / 1e6:7.1f} MB  cold/median {r['cold_s'] / r['median']:.2f}")


out, curves = {}, {}
for attention in ("math", "fused"):
    print(f"\nplain ViT, D {DIM}, {DEPTH} blocks, fp32, {attention} attention (FLOP crossover at N = {crossover(DIM, PATCH)[0]})")
    curves[attention] = curve = [measure("plain", s, attention) for s in SIDES]
    for r in curve:
        show(r)
    f = [r["flops"] for r in curve]
    e = time_exponents(f, [r["median"] for r in curve])
    rng = np.random.default_rng(0)
    boot = np.array([time_exponents(f, [np.median(rng.choice(r["times_s"], 20)) for r in curve]) for _ in range(500)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    assert not find_mixed_conditions(curve)
    out[f"plain {attention}"] = {"n": [r["n"] for r in curve], "median_ms": [1000 * r["median"] for r in curve],
                                 "gflops_per_s": [r["flops"] / r["median"] / 1e9 for r in curve],
                                 "peak_mb": [r["peak_bytes"] / 1e6 for r in curve], "exponents": e,
                                 "exponent_low": lo.tolist(), "exponent_high": hi.tolist()}
    print("  exponent d log(time) / d log(FLOPs), 95% from resampled runs: "
          + "  ".join(f"{a['n']}-{b['n']}: {x:.2f} [{u:.2f}, {v:.2f}]" for a, b, x, u, v in zip(curve, curve[1:], e, lo, hi)))

print("\nattention call alone: share of the block time, against the share of FLOPs")
for i, side in list(enumerate(SIDES))[2:]:
    n = side * side
    q = torch.randn(1, HEADS, n, DIM // HEADS)
    shares = {}
    for attention in ("math", "fused"):
        with backend(attention):
            t = summarize(time_runs(lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q), 10, 2))["median"]
        shares[attention] = DEPTH * t / curves[attention][i]["median"]
    out[f"attention share N {n}"] = {"flops": attention_share(n, DIM), **shares}
    print(f"  N {n:5d}  FLOP share {attention_share(n, DIM):.2f}  time share " + "  ".join(f"{k} {v:.2f}" for k, v in shares.items()))

print("\nsame token count, two architectures (fp32, math attention)")
for side in (14, 24, 32):
    a, b = (measure(m, side) for m in ("plain", "hierarchical"))
    out[f"architectures N {side * side}"] = d = {"time_ratio": a["median"] / b["median"], "flop_ratio": a["flops"] / b["flops"]}
    show(a)
    show(b)
    print(f"    plain / hierarchical: time {d['time_ratio']:.2f}x, FLOPs {d['flop_ratio']:.2f}x")

print("\ndtype and batch at N = 196 (math attention)")
for dtype, batch in (("fp32", 1), ("bf16", 1), ("fp32", 4)):
    r = measure("plain", 14, dtype=dtype, batch=batch, repeats=20 if dtype == "fp32" else 5)
    out[f"{dtype} batch {batch}"] = {"ms_per_image": 1000 * r["median"] / batch, "peak_mb": r["peak_bytes"] / 1e6}
    print(f"  {dtype} batch {batch}: {1000 * r['median'] / batch:.2f} ms per image, {r['flops'] / r['median'] / 1e9:.1f} GFLOP/s")

switched = [m if m["n"] <= 576 else f for m, f in zip(curves["math"], curves["fused"])]
e = time_exponents([r["flops"] for r in switched], [r["median"] for r in switched])
out["switched backend"] = {"exponents": e, "mixed": find_mixed_conditions(switched)}
print("\nBREAK: math up to N = 576, fused above. Exponents " + "  ".join(f"{x:.2f}" for x in e)
      + f"; mixed conditions: {find_mixed_conditions(switched)}")
print("wrote", labkit.write_run(LAB, "latency", raw, {
    "question": "Does measured encoder time follow predicted FLOPs, within and across architectures?",
    "workload": {"configuration": f"D {DIM}, {HEADS} heads, {DEPTH} blocks, one thread, 20 warm runs per condition"},
    "aggregated_metrics": out,
    "confidence": {"method": "bootstrap over the 20 runs of one process", "confidence_level": 0.95, "intervals": {}},
    "known_limitations": ["CPU times of random-weight toys; no GPU", "runs inside one process are not independent",
                          "peak memory counts live tensors, not allocator or kernel buffers"]}))
