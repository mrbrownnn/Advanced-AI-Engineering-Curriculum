"""Context assembly as constrained selection (Lesson 10.3). You write all four functions.

A candidate list is a list of Chunk objects (fixtures/world.py), best rank first.
Every function returns a new list and leaves its input unchanged.
"""
from __future__ import annotations


def fill_budget(chunks: list, budget: int) -> list:
    """Walk in rank order; add a chunk if the running token total stays <= budget.

    A chunk that does not fit is skipped, and the walk continues.
    """
    raise NotImplementedError("HINT: Lesson 10.3's inequality is evaluated for every chunk")


def containment(a: str, b: str) -> float:
    """|words(a) & words(b)| / size of the smaller word set. Use world.words. 0.0 if one is empty."""
    raise NotImplementedError("HINT: sets of words, not lists")


def select_context(chunks: list, budget: int, overlap: float = 0.8) -> list:
    """Constrained selection.

    Remove, before any budget is spent:
    - chunks the user may not read;
    - chunks whose version is older than the document's current version;
    - duplicates: same doc_id and same version as an already kept chunk, with containment
      >= overlap. Keep the better-ranked one. Different passages of one document are
      not duplicates of each other.
    Then fill the budget in rank order.
    """
    raise NotImplementedError("HINT: a chunk you must drop anyway should not cause another chunk to be dropped")


def order_context(chunks: list, how: str) -> list:
    """Reorder without adding or removing anything.

    "rank": best first. "reverse": best last. "ends": best first, second best last,
    third best second, and so on, so the weakest chunks sit in the middle.
    Raise ValueError for any other name.
    """
    raise NotImplementedError("HINT: write out the 'ends' order for five chunks by hand")
