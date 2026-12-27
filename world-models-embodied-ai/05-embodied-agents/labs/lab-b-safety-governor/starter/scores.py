"""Report episodes honestly (Lessons WM5.2 and WM5.4). You write the TODOs."""
from __future__ import annotations


def spl(episodes) -> float:
    """episodes: list of (success, shortest_length, taken_length)."""
    raise NotImplementedError("HINT: a failure adds nothing to the sum but still counts in N.")


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """(low, high) of the Wilson score interval, n >= 1."""
    raise NotImplementedError("HINT: centre and half-width share one denominator.")
