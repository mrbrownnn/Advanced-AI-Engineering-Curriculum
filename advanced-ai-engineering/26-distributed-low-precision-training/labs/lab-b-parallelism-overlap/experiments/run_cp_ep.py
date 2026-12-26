"""Lab B experiment 3: context-parallel designs and expert skew. Arithmetic on synthetic inputs.

    python experiments/run_cp_ep.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from topology import cp_gather_seconds, cp_ring_seconds, expert_seconds  # noqa: E402

rows = []
for transfer in (1.0, 5.0, 10.0, 20.0):
    ring, gather = cp_ring_seconds(8, 10.0, transfer), cp_gather_seconds(8, 10.0, transfer)
    rows.append({"kind": "cp", "transfer_ms": transfer, "ring_ms": ring, "gather_ms": gather})
    print(f"CP, 8 ranks, block compute 10 ms, block transfer {transfer:4.0f} ms: ring {ring:5.0f}  gather {gather:5.0f}")
rng = np.random.default_rng(0)
for skew in (0.0, 0.5, 1.0):
    weight = 1 / np.arange(1, 65) ** skew
    for ranks in (8, 64):
        ratio = []
        for _ in range(200):
            load = rng.multinomial(65536, rng.permutation(weight / weight.sum()))
            slow, mean = expert_seconds(load.tolist(), ranks, 1e-3)
            ratio.append(slow / mean)
        rows.append({"kind": "ep", "skew": skew, "ranks": ranks, "slowest_over_mean": float(np.mean(ratio))})
        print(f"EP, 64 experts on {ranks:2d} ranks, popularity ~ 1/rank^{skew}: slowest / mean = {np.mean(ratio):.2f}")
path = labkit.write_run(LAB, "cp-ep", rows, {
    "question": "When does the ring hide K/V transfers, and what does expert skew cost?",
    "workload": {"configuration": "8 CP ranks; 64 experts, 65,536 tokens, 200 random placements"},
    "aggregated_metrics": {"rows": len(rows)},
    "known_limitations": ["the ring model has no launch latency", "all-to-all time is left out"]})
print(f"wrote {len(rows)} rows to {path}")
