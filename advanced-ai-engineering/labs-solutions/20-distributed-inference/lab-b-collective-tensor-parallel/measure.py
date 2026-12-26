"""Timing of a collective (Lessons 2.3 and 20.2). You write this file."""
from __future__ import annotations

import statistics


def time_op(op, barrier, clock, reps: int, warmup: int) -> list[float]:
    """Run op warmup + reps times on this rank. Return the last reps durations.

    Ranks must enter op together, or you time how late the other rank was. barrier() returns
    when every rank has called it. Its own cost must not be in the result.
    """
    out = []
    for i in range(warmup + reps):
        barrier()
        start = clock()
        op()
        end = clock()
        if i >= warmup:
            out.append(end - start)
    return out


def collective_time(per_rank: list[list[float]]) -> float:
    """per_rank[r][k] is the time of repetition k on rank r. Return one number for the collective.

    A repetition is over when its slowest rank is done. Take the median over repetitions.
    """
    return statistics.median(max(rep) for rep in zip(*per_rank))
