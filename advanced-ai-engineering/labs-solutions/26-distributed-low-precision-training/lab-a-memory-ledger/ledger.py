"""The training memory ledger (Lessons 26.1 and 26.2). You write the TODOs.

Memory is bytes per rank. psi is a parameter count. Assume ideal partitioning unless a
docstring says otherwise.
"""
from __future__ import annotations

import math

from config import Event, Model, Plan


def persistent_bytes(psi: float, n: int, strategy: str) -> float:
    """Resident parameters + gradients + Adam state, 16 bytes per parameter in total.

    strategy: "ddp" (nothing sharded), "zero1", "zero2" or "zero3".
    """
    whole = {"ddp": 16, "zero1": 4, "zero2": 2, "zero3": 0}[strategy]
    return whole * psi + (16 - whole) * psi / n


def step_volume_bytes(psi: float, strategy: str, bytes_per_element: int = 2) -> float:
    """Bytes communicated per rank per step in ZeRO's element-volume model. DDP counts like zero1."""
    return (3 if strategy == "zero3" else 2) * psi * bytes_per_element


def shard_elements(shapes: list[tuple[int, ...]], n: int, api: str) -> int:
    """Elements one rank stores for ONE wrap group with these parameter shapes, with padding.

    "fsdp1": all parameters are flattened into one tensor, which is padded to a multiple of n.
    "fsdp2": each parameter is split along dimension 0, and each is padded to a multiple of n rows.
    """
    if api == "fsdp1":
        return math.ceil(sum(math.prod(s) for s in shapes) / n)
    return sum(math.ceil(s[0] / n) * math.prod(s[1:]) for s in shapes)


def layer_activation_bytes(s: int, b: int, h: int, a: int, t: int, policy: str) -> float:
    """Bytes one layer keeps from forward to backward (the 16-bit formulas in Lesson 26.2).

    s: tokens, b: sequences, h: hidden width, a: heads, t: TP+SP degree. TP+SP is on, so t
    divides every policy, also "full".
    """
    sbh = s * b * h / t
    return {"none": sbh * (34 + 5 * a * s / h), "selective": 34 * sbh, "full": 2 * sbh}[policy]


def replayed_flops(s: int, b: int, h: int, policy: str) -> float:
    """Extra forward FLOPs per layer, summed over TP ranks. Count matrix products only.

    A product [m, k] x [k, n] costs 2mkn. The layer has four h x h projections (Q, K, V, out),
    an MLP h -> 4h -> h, the scores Q K^T, and scores x V. "selective" replays the last two.
    """
    core = 4 * s * s * b * h
    return {"none": 0, "selective": core, "full": core + 24 * s * b * h * h}[policy]


def peak_ledger(model: Model, plan: Plan) -> dict[str, float]:
    """Predicted peak, as separate terms. The predicted peak is the sum of the values.

    persistent  as in persistent_bytes (no padding)
    activation  everything kept, for all layers and all in-flight microbatches
    recompute   what the policy did not keep, for the one layer being replayed
    gather      full 2-byte parameters of the largest wrap group; only zero3 has this
    workspace   plan.workspace
    """
    layer = sum(math.prod(s) for s in model.layer_shapes(plan.tp))
    dims = (plan.seq, plan.batch, model.h, model.heads, plan.tp)
    kept = layer_activation_bytes(*dims, plan.policy)
    return {
        "persistent": persistent_bytes(layer * sum(plan.groups), plan.n, plan.strategy),
        "activation": kept * sum(plan.groups) * plan.in_flight,
        "recompute": 0.0 if plan.policy == "none" else
        layer_activation_bytes(*dims, "none") - (kept if plan.policy == "selective" else 0),
        "gather": 2.0 * layer * max(plan.groups) if plan.strategy == "zero3" else 0.0,
        "workspace": plan.workspace,
    }


def peak_snapshot(events: list[Event]) -> tuple[float, dict[str, float]]:
    """(peak live bytes, live bytes per tag at that moment). First moment wins a tie.

    Leave out tags with nothing alive. A "free" event names only the id.
    """
    alive: dict[str, Event] = {}
    now = peak = 0.0
    best: list[Event] = []
    for e in events:
        if e.op == "free":
            now -= alive.pop(e.id).bytes
            continue
        alive[e.id] = e
        now += e.bytes
        if now > peak:
            peak, best = now, list(alive.values())
    parts: dict[str, float] = {}
    for e in best:
        parts[e.tag] = parts.get(e.tag, 0.0) + e.bytes
    return peak, parts


def largest_fitting_seq(peak_of_seq, capacity: float, step: int = 256, limit: int = 131072) -> int:
    """Largest multiple of `step`, up to `limit`, whose peak is <= capacity. 0 if none fits.

    peak_of_seq(seq) returns bytes and never decreases with seq. Call it at most 20 times.
    """
    lo, hi = 0, limit // step
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if peak_of_seq(mid * step) <= capacity else (lo, mid - 1)
    return lo * step
