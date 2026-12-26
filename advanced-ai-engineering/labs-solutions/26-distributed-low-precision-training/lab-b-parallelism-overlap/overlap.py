"""Overlap and the exposed tail, from intervals (Lesson 26.4). You write the TODOs.

An interval is (start, end). Milliseconds.
"""
from __future__ import annotations

Interval = tuple[float, float]


def serial_channel(ready: list[float], duration: list[float]) -> list[Interval]:
    """Run each bucket's collective on one channel, first ready first served. Results in input order."""
    out: list[Interval] = [(0.0, 0.0)] * len(ready)
    free = 0.0
    for i in sorted(range(len(ready)), key=lambda i: ready[i]):
        start = max(free, ready[i])
        free = start + duration[i]
        out[i] = (start, free)
    return out


def union(intervals: list[Interval]) -> list[Interval]:
    """The same covered time as sorted, disjoint intervals. Touching intervals are joined."""
    out: list[Interval] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def hidden_time(comm: list[Interval], compute: list[Interval]) -> float:
    """Time during which at least one collective AND at least one compute interval is running."""
    return sum(max(0.0, min(b, d) - max(a, c)) for a, b in union(comm) for c, d in union(compute))


def bucket_table(events: list[dict]) -> list[dict]:
    """One row per bucket from Chrome trace events, sorted by bucket.

    Events have "cat" ("compute" or "collective"), "ts" and "dur" in MICROSECONDS, and "args".
    A compute event with args["grad_bucket"] = b produces a gradient for bucket b. A collective
    has args["bucket"]. Return dicts in milliseconds with the keys
    bucket, ready, start, end, queued (start - ready), exposed (part of the collective during
    which no compute runs).
    """
    def span(e):
        return e["ts"] / 1000, (e["ts"] + e["dur"]) / 1000

    compute = [e for e in events if e["cat"] == "compute"]
    busy = [span(e) for e in compute]
    rows = []
    for e in sorted((e for e in events if e["cat"] == "collective"), key=lambda e: e["args"]["bucket"]):
        b, (start, end) = e["args"]["bucket"], span(e)
        ready = max(span(c)[1] for c in compute if c["args"].get("grad_bucket") == b)
        rows.append({"bucket": b, "ready": ready, "start": start, "end": end, "queued": start - ready,
                     "exposed": end - start - hidden_time([(start, end)], busy)})
    return rows


def compute_slowdown(events: list[dict], quiet: list[dict]) -> float:
    """Total compute duration in this trace over the same kernels in a trace without collectives.

    1.0 means no contention. Kernels are matched by "name", which is unique in a trace.
    """
    base = {e["name"]: e["dur"] for e in quiet if e["cat"] == "compute"}
    mine = {e["name"]: e["dur"] for e in events if e["cat"] == "compute"}
    both = base.keys() & mine.keys()
    return sum(mine[k] for k in both) / sum(base[k] for k in both)
