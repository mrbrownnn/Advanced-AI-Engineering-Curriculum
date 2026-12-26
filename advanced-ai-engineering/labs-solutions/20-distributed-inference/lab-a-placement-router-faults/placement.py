"""Placement arithmetic (Lessons 20.1 and 20.6). You write this file.

Units: bytes unless a name ends in _gib. 1 GiB = 2**30 bytes, 1 GB = 10**9 bytes.
All payloads are logical. They are not measured resident footprints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

GIB = 2**30


@dataclass(frozen=True)
class Model:
    params: float
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    bytes_per_param: float = 2
    bytes_per_kv: float = 2


def weight_bytes(m: Model) -> float:
    """Weight payload M_w in bytes."""
    return m.params * m.bytes_per_param


def kv_bytes_per_token(m: Model) -> float:
    """Logical KV payload of one resident token, over all layers."""
    return 2 * m.layers * m.kv_heads * m.head_dim * m.bytes_per_kv


def payload_per_gpu_gib(m: Model, resident_tokens: float, g: int) -> float:
    """(weights + KV) / g, in GiB. Assumes an even split over g GPUs."""
    return (weight_bytes(m) + kv_bytes_per_token(m) * resident_tokens) / g / GIB


def g_min(m: Model, resident_tokens: float, usable_gib: float) -> int:
    """Smallest GPU count whose memory holds the payload, with no headroom."""
    return math.ceil(payload_per_gpu_gib(m, resident_tokens, 1) / usable_gib)


def smallest_tp(m: Model, resident_tokens: float, usable_gib: float, headroom_gib: float = 0.0) -> int:
    """Smallest TP degree that fits AND splits query heads and KV heads evenly.

    headroom_gib is kept free on every GPU. Raise ValueError when no degree works.
    """
    for g in range(1, m.kv_heads + 1):
        if m.kv_heads % g == 0 and m.query_heads % g == 0 \
                and payload_per_gpu_gib(m, resident_tokens, g) <= usable_gib - headroom_gib:
            return g
    raise ValueError("no TP degree fits; add another dimension or cut resident tokens")


def max_resident_tokens(m: Model, g: int, usable_gib: float, headroom_gib: float) -> int:
    """Whole tokens of KV that fit in a group of g GPUs after weights and headroom. Never negative."""
    free = g * (usable_gib - headroom_gib) * GIB - weight_bytes(m)
    return max(0, math.floor(free / kv_bytes_per_token(m)))


def capacity_lost_per_fault(replicas: int) -> float:
    """Fraction of fleet capacity lost when one GPU stops."""
    return 1 / replicas


def expected_availability(q: float, gpus_per_replica: int) -> float:
    """Expected available capacity fraction when each GPU is down independently with probability q."""
    return (1 - q) ** gpus_per_replica


def straggler_loss(slowdown: float, replicas: int) -> float:
    """Fraction of fleet throughput lost when one rank is `slowdown` times slower (>= 1)."""
    return (1 - 1 / slowdown) / replicas
