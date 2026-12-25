"""Exact early stop for plurality voting (Lesson 6.5). It saves work, not quality."""
from __future__ import annotations


def should_stop(votes: list[str], k_max: int) -> bool:
    """True exactly when no set of remaining votes can change, or tie, the current leader.

    votes: answers drawn so far, at most k_max of them. The rival that catches up may be an
    answer nobody has given yet. No votes yet -> False (there is no leader), even though a
    caller may stop for other reasons.
    """
    raise NotImplementedError("HINT: Give all remaining votes to the strongest possible rival.")


def vote_with_stop(answers: list[str], k_max: int) -> tuple[str, int]:
    """Consume answers one by one, stop as soon as should_stop allows, at the latest at k_max.

    Returns (plurality answer over the consumed votes, number consumed). On a tie at k_max
    the answer drawn first wins. answers must hold at least k_max entries.
    """
    raise NotImplementedError("HINT: Check after every vote.")
