"""Total work and critical path of a set of branches (Lesson 6.5). Reused by Lab D."""
from __future__ import annotations


def total_work(durations: list[float]) -> float:
    """Executed work in accelerator-seconds. It does not depend on the number of workers."""
    raise NotImplementedError("HINT: Every branch is charged.")


def makespan(durations: list[float], workers: int) -> float:
    """Finish time of the last branch when each branch, in the given order, starts on the
    worker that becomes free first. No queueing from other requests. 0.0 for no branches.
    ValueError if workers < 1.
    """
    raise NotImplementedError("HINT: Track when each worker becomes free.")
