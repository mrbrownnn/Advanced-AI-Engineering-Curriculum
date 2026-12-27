"""Lab A experiment 2: real CPU time and peak memory of your attention functions at toy sizes.

    python experiments/run_scaling.py
"""
import pathlib
import subprocess
import sys
import time

import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from attention import full_attention, loglog_slope, spatial_attention, temporal_attention, time_call  # noqa: E402
from budget import score_entries  # noqa: E402

torch.set_num_threads(1)
D, TS, SS = 64, (2, 4, 8, 16), (16, 64, 256)
rows, slopes = [], {}


def layers(pattern, x):
    if pattern == "full":
        return full_attention(x, x, x)
    y = spatial_attention(x, x, x)
    return temporal_attention(y, y, y)


for s in SS:
    for pattern in ("full", "factored"):
        times = []
        for t in TS:
            x = torch.randn(t, s, D, generator=torch.Generator().manual_seed(0))
            seconds = time_call(lambda: layers(pattern, x), time.perf_counter)
            times.append(seconds)
            entries = score_entries(t, s, pattern)
            rows.append({"kind": "time", "S": s, "T": t, "pattern": pattern, "entries": entries,
                         "ms": seconds * 1e3, "ns_per_entry": seconds * 1e9 / entries})
        slopes[f"S={s} {pattern}"] = {
            "measured_slope": loglog_slope(TS, times),
            "slope_of_entry_formula": loglog_slope(TS, [score_entries(t, s, pattern) for t in TS]),
            "measured_slope_last_doubling": loglog_slope(TS[-2:], times[-2:])}

# Peak memory: growth of the resident peak in a fresh process that makes one full-attention call.
CHILD = """
import resource, sys, torch
torch.set_num_threads(1)
import torch.nn.functional as F
n, mode = int(sys.argv[1]), sys.argv[2]
unit = 1 if sys.platform == "darwin" else 1024
w = torch.randn(64, 64); F.scaled_dot_product_attention(w, w, w); torch.softmax(w @ w.T, -1) @ w
x = torch.randn(n, 64)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
if mode == "stored":
    torch.softmax(x @ x.T / 8, -1) @ x
else:
    F.scaled_dot_product_attention(x[None, None], x[None, None], x[None, None])
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * unit / 1e6)
"""
memory = {}
for n in (2048, 4096):
    for mode in ("stored", "kernel"):
        out = subprocess.run([sys.executable, "-c", CHILD, str(n), mode], capture_output=True, text=True, check=True)
        memory[f"N={n} {mode}"] = float(out.stdout)
        rows.append({"kind": "memory", "N": n, "mode": mode, "peak_growth_mb": float(out.stdout),
                     "one_score_matrix_mb": n * n * 4 / 1e6})

for r in rows:
    if r["kind"] == "time":
        print(f"S={r['S']:4d} T={r['T']:3d} {r['pattern']:9s} {r['ms']:9.3f} ms  {r['ns_per_entry']:7.2f} ns/entry")
for key, v in slopes.items():
    print(f"{key:15s} exponent of T: measured {v['measured_slope']:.2f}, last doubling "
          f"{v['measured_slope_last_doubling']:.2f}, entry formula {v['slope_of_entry_formula']:.2f}")
print("peak growth, MB:", {k: round(v, 1) for k, v in memory.items()})
path = labkit.write_run(LAB, "scaling", rows, {
    "question": "Does attention time follow the entry formulas, and from which size?",
    "workload": {"configuration": f"d={D}, one head, float32, one thread, T={TS}, S={SS}, median of 5"},
    "aggregated_metrics": {"slopes": slopes, "peak_memory_growth_mb": memory},
    "known_limitations": ["one CPU, one run, median of 5 calls; load on the machine moves the times",
                          "peak memory is process growth, which includes allocator behaviour"],
    "notes": "real CPU measurement; says nothing about a GPU kernel"})
print(f"wrote {len(rows)} rows to {path}")
