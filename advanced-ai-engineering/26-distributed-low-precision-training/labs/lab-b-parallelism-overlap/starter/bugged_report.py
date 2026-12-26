"""Summarize one training step from a Chrome trace: the numbers a dashboard would show."""
from __future__ import annotations


def step_report(events: list[dict]) -> dict:
    """compute_ms, comm_ms, overlap_ms, overlap_percent (of comm_ms), step_ms."""
    spans = {"compute": [], "collective": []}
    for e in events:
        if e["cat"] in spans:
            spans[e["cat"]].append((e["ts"] / 1000, (e["ts"] + e["dur"]) / 1000))
    comm = sum(b - a for a, b in spans["collective"])
    overlap = 0.0
    for a, b in spans["collective"]:
        covered = sum(max(0.0, min(b, d) - max(a, c)) for c, d in spans["compute"])
        overlap += min(covered, b - a)
    everything = spans["compute"] + spans["collective"]
    return {
        "compute_ms": sum(b - a for a, b in spans["compute"]),
        "comm_ms": comm,
        "overlap_ms": overlap,
        "overlap_percent": 100 * overlap / comm if comm else 0.0,
        "step_ms": max(b for _, b in everything) - min(a for a, _ in everything),
    }
