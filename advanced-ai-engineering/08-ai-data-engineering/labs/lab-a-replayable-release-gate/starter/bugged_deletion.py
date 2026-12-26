"""A deletion planner taken from a working pipeline. Lesson 8.1.

`parents` maps every record id to the ids it was derived from (an empty list for
source records). Generator jobs number their outputs in creation order, so a
record is always created after its parents.
"""
from __future__ import annotations


def affected_records(parents: dict[str, list[str]], requested) -> set[str]:
    """Ids that must leave every release when `requested` ids are deleted."""
    affected = set(requested)
    for rid in sorted(parents):
        if any(p in affected for p in parents[rid]):
            affected.add(rid)
    return affected
