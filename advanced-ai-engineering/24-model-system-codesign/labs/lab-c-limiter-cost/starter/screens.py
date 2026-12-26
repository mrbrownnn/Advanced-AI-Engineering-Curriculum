"""Batch ceilings per resource and the screening limiter (Lesson 24.3). You write this file."""
from __future__ import annotations


def ceilings(candidate, context: int, tpot_s: float, scheduler_cap: int) -> dict[str, int]:
    """Largest whole decode batch each resource allows at `context` retained tokens and this TPOT.

    Keys: kv, bandwidth, compute, scheduler, and network if the candidate has all-to-all traffic
    (payload only; a batch spreads evenly over the GPUs and Gamma stretches the time).
    Bandwidth: assume that a step reads every stored weight once. For a sparse model that is an upper
    bound on the bytes, and close to exact for large batches.
    Never negative. See fixtures/world.py Candidate for the fields and units.
    """
    raise NotImplementedError("HINT: for each resource write demand(B) <= capacity, then solve for B.")


def limiter(ceiling: dict[str, int]) -> str:
    """The resource with the smallest ceiling."""
    raise NotImplementedError("HINT: this is a hypothesis about the replica, not a diagnosis.")


def pressures(candidate, batch: int, context: int, tpot_s: float, scheduler_cap: int) -> dict[str, float]:
    """Demand over capacity per resource at `batch`, with the same keys and assumptions as ceilings."""
    raise NotImplementedError("HINT: at batch 0, one of these is not zero.")
