"""Expert parallelism with skewed routing and redundant copies (Lesson 20.4). You write this file.

A placement is a list with one entry per rank: the list of expert ids hosted on that rank. An
expert may be on several ranks. Its assignments are then split evenly over its copies.
"""
from __future__ import annotations


def rank_loads(expert_load, placement) -> list[float]:
    """Assignments per rank. Raise ValueError if an expert with load > 0 has no copy.

    The sum over ranks equals sum(expert_load): a copy moves work, it does not add work.
    """
    raise NotImplementedError("HINT: count the copies of every expert first.")


def slowdown(loads) -> float:
    """Layer time relative to a perfectly even split over the same ranks (>= 1)."""
    raise NotImplementedError("HINT: the combine waits for the last rank.")


def add_copies(expert_load, placement, extra_slots: int) -> list[list[int]]:
    """Greedy: use up to extra_slots more expert slots to lower the worst rank load.

    One rank may take at most one extra expert, and never a second copy of an expert it has.
    Repeat: take the most loaded rank; copy one of its experts to one rank that may still take
    one; choose the pair with the lowest worst-rank load after the move (first pair on a tie, in
    order of expert id, then rank id). Stop when no pair lowers it. Return a new placement.
    """
    raise NotImplementedError(
        "HINT: try every legal pair and measure it with rank_loads. Do not change the "
        "input lists.")
