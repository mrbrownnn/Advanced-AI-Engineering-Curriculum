"""Capacity report for the uplink of a prefill pool. It was used to approve a 10 GB/s link.

All prefill replicas are behind ONE uplink. Transfers are sequential: a request's KV is sent in
one piece after its prefill. The uplink sends one transfer at a time, in order of readiness.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Finished:
    """A finished prefill that waits for its transfer."""
    rid: int
    replica: int
    end_s: float
    size: float      # KV bytes


def link_report(prefills: list[Finished], bandwidth: float, setup_s: float = 0.005) -> dict:
    """rows: (rid, send_start_s, send_end_s). tail: prefill end to usable KV. busy: share of the
    time from the first send to the last in which the uplink was sending."""
    free_at: dict[int, float] = {}
    rows, tails = [], []
    for p in sorted(prefills, key=lambda p: (p.end_s, p.rid)):
        start = max(p.end_s, free_at.get(p.replica, 0.0))
        end = start + p.size / bandwidth
        free_at[p.replica] = end
        rows.append((p.rid, start, end))
        tails.append(end + setup_s - p.end_s)
    span = max(end for _, _, end in rows) - min(start for _, start, _ in rows)
    busy = sum(end - start for _, start, end in rows) / (span * len(free_at))
    return {"rows": rows, "mean_tail_s": sum(tails) / len(tails), "max_tail_s": max(tails), "busy": busy}
