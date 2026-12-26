"""Simulated multimodal server (given, do not edit). Simulated clock; not a real system.

measure() "runs" one request and returns what an instrumented server would log:
the arrival time, the emit time and the spans of the declared stages. Durations jitter
around the true costs, and the server may spend time that no declared stage covers.
"""
from __future__ import annotations

import random

_JITTER = 0.04
_COPY_MS_PER_IMAGE = 6.0


def measure(costs: dict, n_images: int, cpu_workers: int, seed: int) -> dict:
    rng = random.Random(seed * 1000 + n_images * 10 + cpu_workers)

    def dur(x):
        return x * rng.uniform(1 - _JITTER, 1 + _JITTER)

    t0 = rng.uniform(100.0, 1000.0)
    spans, ends = [], {}

    def add(name, start, duration, deps):
        spans.append({"name": name, "start": start, "end": start + duration, "deps": deps})
        ends[name] = start + duration

    free = [(t0, None)] * cpu_workers
    for i in range(n_images):
        k = min(range(cpu_workers), key=lambda j: free[j][0])
        start, prev = free[k]
        add(f"prep{i}", start, dur(costs["decode"] + costs["processor"]), [prev] if prev else [])
        free[k] = (ends[f"prep{i}"], f"prep{i}")
    qstart = ends["prep0"] if n_images else t0
    add("queue", qstart, dur(costs["queue"]), ["prep0"] if n_images else [])
    last = "queue"
    for i in range(n_images):
        ready = max(ends[f"prep{i}"], ends[last]) + dur(_COPY_MS_PER_IMAGE)
        add(f"enc{i}", ready, dur(costs["encoder"]), [f"prep{i}", last])
        last = f"enc{i}"
    if n_images:
        add("projector", ends[last], dur(costs["projector"]), [last])
        last = "projector"
    add("prefill", ends[last], dur(costs["prefill"]), [last])
    add("emit", ends["prefill"], dur(costs["emit"]), ["prefill"])
    return {"t_arrive": t0, "t_emit": ends["emit"], "spans": spans}
