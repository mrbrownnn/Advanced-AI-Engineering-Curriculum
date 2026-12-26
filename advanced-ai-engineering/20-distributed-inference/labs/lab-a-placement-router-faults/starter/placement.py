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
    raise NotImplementedError("HINT: parameters times bytes per parameter.")


def kv_bytes_per_token(m: Model) -> float:
    """Logical KV payload of one resident token, over all layers."""
    raise NotImplementedError(
        "HINT: a token stores two vectors per layer and per KV head. Query heads store "
        "nothing.")


def payload_per_gpu_gib(m: Model, resident_tokens: float, g: int) -> float:
    """(weights + KV) / g, in GiB. Assumes an even split over g GPUs."""
    raise NotImplementedError("HINT: which unit does the function name ask for?")


def g_min(m: Model, resident_tokens: float, usable_gib: float) -> int:
    """Smallest GPU count whose memory holds the payload, with no headroom."""
    raise NotImplementedError("HINT: you cannot buy a fraction of a GPU.")


def smallest_tp(m: Model, resident_tokens: float, usable_gib: float, headroom_gib: float = 0.0) -> int:
    """Smallest TP degree that fits AND splits query heads and KV heads evenly.

    headroom_gib is kept free on every GPU. Raise ValueError when no degree works.
    """
    raise NotImplementedError(
        "HINT: g_min can be a number that does not divide the heads. Which degrees are "
        "legal?")


def max_resident_tokens(m: Model, g: int, usable_gib: float, headroom_gib: float) -> int:
    """Whole tokens of KV that fit in a group of g GPUs after weights and headroom. Never negative."""
    raise NotImplementedError("HINT: subtract from the whole group first, then divide by bytes per token.")


def capacity_lost_per_fault(replicas: int) -> float:
    """Fraction of fleet capacity lost when one GPU stops."""
    raise NotImplementedError("HINT: which GPUs stop producing tokens when this one stops?")


def expected_availability(q: float, gpus_per_replica: int) -> float:
    """Expected available capacity fraction when each GPU is down independently with probability q."""
    raise NotImplementedError("HINT: a replica needs all of its GPUs.")


def straggler_loss(slowdown: float, replicas: int) -> float:
    """Fraction of fleet throughput lost when one rank is `slowdown` times slower (>= 1)."""
    raise NotImplementedError("HINT: a group that takes s times longer still produces something.")
