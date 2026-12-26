"""Expert parallelism with skewed routing and redundant copies (Lesson 20.4). You write this file.

A placement is a list with one entry per rank: the list of expert ids hosted on that rank. An
expert may be on several ranks. Its assignments are then split evenly over its copies.
"""
from __future__ import annotations


def rank_loads(expert_load, placement) -> list[float]:
    """Assignments per rank. Raise ValueError if an expert with load > 0 has no copy.

    The sum over ranks equals sum(expert_load): a copy moves work, it does not add work.
    """
    copies = [sum(e in rank for rank in placement) for e in range(len(expert_load))]
    if any(load > 0 and c == 0 for load, c in zip(expert_load, copies)):
        raise ValueError("an expert with load has no copy")
    return [sum(expert_load[e] / copies[e] for e in rank) for rank in placement]


def slowdown(loads) -> float:
    """Layer time relative to a perfectly even split over the same ranks (>= 1)."""
    return max(loads) * len(loads) / sum(loads)


def add_copies(expert_load, placement, extra_slots: int) -> list[list[int]]:
    """Greedy: use up to extra_slots more expert slots to lower the worst rank load.

    One rank may take at most one extra expert, and never a second copy of an expert it has.
    Repeat: take the most loaded rank; copy one of its experts to one rank that may still take
    one; choose the pair with the lowest worst-rank load after the move (first pair on a tie, in
    order of expert id, then rank id). Stop when no pair lowers it. Return a new placement.
    """
    place, extended = [list(r) for r in placement], set()
    for _ in range(extra_slots):
        loads = rank_loads(expert_load, place)
        worst = loads.index(max(loads))
        best = None
        for e in sorted(place[worst]):
            for r in range(len(place)):
                if r in extended or e in place[r]:
                    continue
                trial = [q + [e] if i == r else q for i, q in enumerate(place)]
                key = (max(rank_loads(expert_load, trial)), e, r)
                if best is None or key < best:
                    best = key
        if best is None or best[0] >= max(loads):
            break
        place[best[2]].append(best[1])
        extended.add(best[2])
    return place
