"""Provided. A synthetic allocation trace of one training step on one rank.

This is a SIMULATION, not a recording. Its assumptions:
- parameters and gradients use 2 bytes per element, optimizer state 12 (Lesson 26.1 layout);
- a wrap group is materialized as a whole, and is freed as a whole;
- in backward, the full gradient of a group exists until its reduce-scatter ends;
- shards are padded as your ledger.shard_elements says;
- recomputation regenerates one layer at a time;
- workspace is one constant block.
"""
from __future__ import annotations

import math

from config import Event, Model, Plan
from ledger import shard_elements

BLOCK = 2 * 2 ** 20     # the pool hands out multiples of 2 MiB


def step_trace(model: Model, plan: Plan) -> list[Event]:
    ev: list[Event] = []

    def alloc(id, tag, size):
        if size:
            ev.append(Event("alloc", id, tag, float(size)))
            live.add(id)

    def free(id):
        if id in live:
            live.remove(id)
            ev.append(Event("free", id, "", 0.0))

    live: set[str] = set()
    shapes = model.layer_shapes(plan.tp)
    layer = sum(math.prod(s) for s in shapes)
    shard = 0
    for size in plan.groups:
        api = plan.api if plan.strategy == "zero3" else "fsdp1"
        shard += shard_elements(shapes * size, plan.n, api)
    total = layer * sum(plan.groups)
    whole = {"ddp": 16, "zero1": 4, "zero2": 2, "zero3": 0}[plan.strategy]
    alloc("state", "persistent", whole * total + (16 - whole) * shard)
    alloc("workspace", "workspace", plan.workspace)

    sbh = plan.seq * plan.batch * model.h / plan.tp
    score = 5 * model.heads * plan.seq / model.h
    keep = {"none": 34 + score, "selective": 34, "full": 2}[plan.policy] * sbh
    redo = {"none": 0, "selective": score, "full": 34 + score}[plan.policy] * sbh
    for i in range(plan.in_flight - 1):
        alloc(f"earlier{i}", "activation", keep * sum(plan.groups))

    for g, size in enumerate(plan.groups):
        if plan.strategy == "zero3":
            alloc(f"param{g}", "gather", 2 * size * layer)
        for k in range(size):
            alloc(f"act{g}.{k}", "activation", keep)
        free(f"param{g}")
    for g, size in reversed(list(enumerate(plan.groups))):
        if plan.strategy == "zero3":
            alloc(f"param{g}", "gather", 2 * size * layer)
        if plan.strategy in ("zero2", "zero3"):
            alloc(f"grad{g}", "gradient", 2 * size * layer)
        for k in reversed(range(size)):
            alloc("redo", "recompute", redo)
            free("redo")
            free(f"act{g}.{k}")
        free(f"param{g}")
        free(f"grad{g}")
    return ev


def replay_pool(events: list[Event], capacity: float = math.inf) -> float | None:
    """Peak reserved bytes of a small caching pool, or None if the step runs out of memory.

    Freed blocks stay cached. When the pool would pass `capacity` it drops its cache once,
    then gives up.
    """
    cached: list[int] = []
    used: dict[str, int] = {}
    reserved = peak = 0
    for e in events:
        if e.op == "free":
            cached.append(used.pop(e.id))
            continue
        need = math.ceil(e.bytes / BLOCK) * BLOCK
        fit = [c for c in cached if need <= c <= 1.25 * need]
        if fit:
            cached.remove(min(fit))
            used[e.id] = min(fit)
            continue
        if reserved + need > capacity:
            reserved -= sum(cached)
            cached.clear()
            if reserved + need > capacity:
                return None
        used[e.id] = need
        reserved += need
        peak = max(peak, reserved)
    return peak
