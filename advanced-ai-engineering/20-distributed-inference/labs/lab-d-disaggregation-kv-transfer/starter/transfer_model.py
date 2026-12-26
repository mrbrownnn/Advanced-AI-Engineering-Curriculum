"""KV transfer arithmetic for one request and for a pool (Lesson 20.5). You write this file.

Units: seconds, bytes, bytes per second.
"""
from __future__ import annotations


def transfer_bytes(bytes_per_token: float, prompt_tokens: int, cached_tokens: int = 0) -> float:
    """KV bytes to move. cached_tokens are already at the decode side."""
    raise NotImplementedError("HINT: only tokens that the decode side does not hold.")


def sequential_tail(size: float, bandwidth: float, setup_s: float) -> float:
    """Time from the end of prefill until the KV is usable, when sending starts after prefill."""
    raise NotImplementedError("HINT: all bytes, plus the fixed part.")


def layerwise_tail(size: float, bandwidth: float, setup_s: float, prefill_s: float, layers: int) -> float:
    """The same time when each layer is sent as soon as it is computed.

    The layers are equal and are computed one after another in prefill_s. The link carries one
    layer at a time and serves this request only. setup_s is charged once, after the last byte.
    The formula must also hold when the link is slower than prefill.
    """
    raise NotImplementedError(
        "HINT: if the link keeps up, one layer remains at the end. If not, when does the "
        "link start and how long is it busy?")


def link_utilization(requests_per_s: float, mean_bytes: float, bandwidth: float) -> float:
    """Demand of the whole prefill pool over achieved bandwidth. Above 1, the queue grows without end."""
    raise NotImplementedError("HINT: bytes per second over bytes per second.")
