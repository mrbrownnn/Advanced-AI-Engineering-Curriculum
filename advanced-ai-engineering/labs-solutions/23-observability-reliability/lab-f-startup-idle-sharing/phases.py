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
    by = {p["name"]: p for p in phases}
    if len(by) != len(phases):
        raise ValueError("duplicate phase name")
    done: dict = {}

    def finish(name, seen=()):
        if name in done:
            return done[name]
        if name not in by or name in seen:
            raise ValueError(f"unknown dependency or cycle at {name}")
        p = by[name]
        before = [finish(a, (*seen, name)) for a in p["after"]]
        start, path = max(before, default=(0.0, []), key=lambda x: float("inf") if x[0] is None else x[0])
        if start is None:
            done[name] = (None, path)
        elif p["seconds"] is None:
            done[name] = (None, [*path, name])
        else:
            done[name] = (start + p["seconds"], [*path, name])
        return done[name]

    results = [finish(n) for n in by]
    stuck = [r for r in results if r[0] is None]
    if stuck:
        return stuck[0]
    return max(results, key=lambda x: x[0], default=(0.0, []))


def payload_bound(payload_bytes: float, bytes_per_s: float) -> float:
    """Lower bound in seconds for moving the payload. Raise ValueError if bytes_per_s <= 0."""
    if bytes_per_s <= 0:
        raise ValueError("bandwidth must be positive")
    return payload_bytes / bytes_per_s


def saving_if_scaled(phases, name: str, factor: float) -> float:
    """Seconds saved on the critical path if phase `name` takes factor x its duration.
    All phases must have finished. Raise ValueError for an unknown name."""
    if name not in {p["name"] for p in phases}:
        raise ValueError(name)
    faster = [{**p, "seconds": p["seconds"] * factor} if p["name"] == name else p for p in phases]
    return critical_path(phases)[0] - critical_path(faster)[0]
