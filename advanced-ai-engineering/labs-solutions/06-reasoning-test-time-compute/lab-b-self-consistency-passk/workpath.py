"""Total work and critical path of a set of branches (Lesson 6.5). Reused by Lab D."""
from __future__ import annotations

import heapq


def total_work(durations: list[float]) -> float:
    """Executed work in accelerator-seconds. It does not depend on the number of workers."""
    return float(sum(durations))


def makespan(durations: list[float], workers: int) -> float:
    """Finish time of the last branch when each branch, in the given order, starts on the
    worker that becomes free first. No queueing from other requests. 0.0 for no branches.
    ValueError if workers < 1.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    free = [0.0] * workers
    for d in durations:
        heapq.heappush(free, heapq.heappop(free) + d)
    return max(free)
