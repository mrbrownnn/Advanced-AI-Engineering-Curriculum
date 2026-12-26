"""Closed-form step accounting (Lessons 27.5-27.6). You write this file.

Lengths are in tokens, rates in tokens/s of one sequence, times in seconds.
"""
from __future__ import annotations


def gen_seconds(lengths, rate: float) -> float:
    """Generation time of a synchronous step when every response has its own slot."""
    raise NotImplementedError("HINT: when does the step stop waiting?")


def slot_utilization(lengths) -> float:
    """Share of the reserved slot-steps that produce a token, in the same setting."""
    raise NotImplementedError("HINT: every slot is held until the longest response ends.")


def step_table(stages: dict) -> dict:
    """{"total": seconds, "fraction": {stage: share}} from {stage: seconds}."""
    raise NotImplementedError("HINT: a synchronous step runs its stages one after another.")


def sync_seconds(model_bytes: float, bytes_per_s: float) -> float:
    """Lower bound for one weight copy. The bandwidth is in BYTES per second."""
    raise NotImplementedError("HINT: 25 Gb/s is not 25 GB/s.")


def can_start(n_r: int, version: int, batch: int, eta: int) -> bool:
    """AReaL's admission rule: may trajectory number n_r (1-indexed) start generating now?

    version is the trainer's current policy version i, eta the allowed version lag.
    """
    raise NotImplementedError("HINT: which version will consume trajectory n_r?")


def overlong_penalty(length: int, max_len: int, cache: int) -> float:
    """DAPO's soft punishment: 0 up to max_len - cache, then linear down to -1 at max_len."""
    raise NotImplementedError("HINT: Lesson 27.5 has the formula and one value to check.")
