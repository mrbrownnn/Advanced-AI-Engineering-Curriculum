"""Startup phases as a dependency graph."""
from __future__ import annotations


def critical_path(phases) -> tuple:
    """phases: list of {"name", "seconds", "after": [names]}.

    A phase starts when all phases in `after` have finished. Return (total_seconds, [names
    on the longest causal path, first to last]). Break ties by any one path.
    A phase with seconds None never finished: return (None, path up to and including it,
    taking the first such phase in the list).
    Raise ValueError for a duplicate name, an unknown dependency or a cycle.
    """
    raise NotImplementedError("HINT: a phase finishes at the latest finish of its inputs plus its own time")


def payload_bound(payload_bytes: float, bytes_per_s: float) -> float:
    """Lower bound in seconds for moving the payload. Raise ValueError if bytes_per_s <= 0."""
    raise NotImplementedError("HINT: bytes over bytes per second")


def saving_if_scaled(phases, name: str, factor: float) -> float:
    """Seconds saved on the critical path if phase `name` takes factor x its duration.
    All phases must have finished. Raise ValueError for an unknown name."""
    raise NotImplementedError("HINT: recompute the whole path; a phase off the path saves nothing")
