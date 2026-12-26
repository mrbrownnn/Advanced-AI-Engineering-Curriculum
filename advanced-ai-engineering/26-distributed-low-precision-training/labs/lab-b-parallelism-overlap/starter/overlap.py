"""Overlap and the exposed tail, from intervals (Lesson 26.4). You write the TODOs.

An interval is (start, end). Milliseconds.
"""
from __future__ import annotations

Interval = tuple[float, float]


def serial_channel(ready: list[float], duration: list[float]) -> list[Interval]:
    """Run each bucket's collective on one channel, first ready first served. Results in input order."""
    raise NotImplementedError("HINT: a collective starts when its bucket is ready and the channel is free.")


def union(intervals: list[Interval]) -> list[Interval]:
    """The same covered time as sorted, disjoint intervals. Touching intervals are joined."""
    raise NotImplementedError("HINT: sort by start, then either extend the last interval or open a new one.")


def hidden_time(comm: list[Interval], compute: list[Interval]) -> float:
    """Time during which at least one collective AND at least one compute interval is running."""
    raise NotImplementedError("HINT: a moment counts once, however many kernels run in it.")


def bucket_table(events: list[dict]) -> list[dict]:
    """One row per bucket from Chrome trace events, sorted by bucket.

    Events have "cat" ("compute" or "collective"), "ts" and "dur" in MICROSECONDS, and "args".
    A compute event with args["grad_bucket"] = b produces a gradient for bucket b. A collective
    has args["bucket"]. Return dicts in milliseconds with the keys
    bucket, ready, start, end, queued (start - ready), exposed (part of the collective during
    which no compute runs).
    """
    raise NotImplementedError("HINT: a bucket is ready when its LAST gradient is ready. Convert the units once, at the edge.")


def compute_slowdown(events: list[dict], quiet: list[dict]) -> float:
    """Total compute duration in this trace over the same kernels in a trace without collectives.

    1.0 means no contention. Kernels are matched by "name", which is unique in a trace.
    """
    raise NotImplementedError("HINT: compare the same kernels. Which events must stay out of both sums?")
