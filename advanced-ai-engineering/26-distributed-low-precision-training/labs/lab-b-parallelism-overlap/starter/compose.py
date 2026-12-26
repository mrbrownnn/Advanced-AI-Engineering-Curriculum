"""Provided. One SIMULATED training step for a DP x TP x PP plan, built from your functions.

Assumptions: total compute per rank is the same for every plan; TP collectives block compute;
gradient buckets are launched in the last backward of each stage and share one channel per rank;
all numbers in World are synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass

from overlap import serial_channel
from pipeline import simulate_1f1b
from topology import allreduce_seconds, axis_groups, crosses_nodes


@dataclass(frozen=True)
class World:
    """What is true about the machine and the model. Defaults: no trouble of any kind."""
    per_node: int = 8
    fast: tuple[float, float] = (2e-6, 200e9)       # alpha (s), bandwidth (bytes/s) inside a node
    slow: tuple[float, float] = (2e-6, 200e9)       # the same between nodes
    slow_stage: float = 1.0                         # compute time factor of the last stage, if pp > 1
    late_parameter: bool = False                    # one parameter in the first bucket gets its gradient last
    compute: float = 2.0                            # seconds per rank per step, 1/3 of it forward
    layers: int = 32
    params: float = 7e9
    tokens: int = 2 ** 20                           # per step, over all ranks
    h: int = 4096


@dataclass(frozen=True)
class Config:
    dp: int
    tp: int
    pp: int
    tp_inner: bool = True       # True: TP neighbours are adjacent ranks. False: DP neighbours are.
    buckets: int = 4
    m: int = 16


def run_step(c: Config, w: World) -> dict:
    """step seconds, sum of the communication durations on the busiest rank, and the parts."""
    axes = [("dp", c.dp), ("pp", c.pp), ("tp", c.tp)] if c.tp_inner else [("tp", c.tp), ("pp", c.pp), ("dp", c.dp)]
    link = {n: w.slow if crosses_nodes(axis_groups(axes, n), w.per_node) else w.fast for n, _ in axes}
    activation = w.tokens / c.dp / c.m * w.h * 2            # bytes per microbatch at a layer boundary
    tp_each = allreduce_seconds(activation, c.tp, *link["tp"]) if c.tp > 1 else 0.0
    tp_pass = 2 * tp_each * w.layers / c.pp                 # two all-reduces per layer in each direction
    hop = link["pp"][0] + activation / c.tp / link["pp"][1] if c.pp > 1 else 0.0
    slow = [1.0] * (c.pp - 1) + [w.slow_stage if c.pp > 1 else 1.0]
    forward = [w.compute / 3 / c.m * f + tp_pass for f in slow]
    backward = [2 * w.compute / 3 / c.m * f + tp_pass for f in slow]
    slots = simulate_1f1b(forward, backward, c.m, hop)
    compute_end = max(s.end for s in slots)

    grad = 2 * w.params / c.tp / c.pp
    each = allreduce_seconds(grad / c.buckets, c.dp, *link["dp"]) if c.dp > 1 else 0.0
    end = compute_end
    for k in range(c.pp):
        last = [s for s in slots if s.stage == k and s.kind == "B"][-1]
        ready = [last.start + (last.end - last.start) * (i + 1) / c.buckets for i in range(c.buckets)]
        if w.late_parameter:
            ready[0] = last.end
        end = max(end, *(b for _, b in serial_channel(ready, [each] * c.buckets)))
    neighbours = min(2, c.pp - 1)       # a middle stage sends one activation and one gradient per microbatch
    parts = {"tp": 2 * tp_pass * c.m, "pp": neighbours * hop * c.m, "dp": each * c.buckets}
    return {"step": end, "aggregate_comm": sum(parts.values()), "exposed_tail": end - compute_end, **parts,
            "idle": 1 - (sum(forward) + sum(backward)) * c.m / c.pp / compute_end}
