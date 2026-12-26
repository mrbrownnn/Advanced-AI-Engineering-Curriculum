"""Corrected deletion planner: reachability no longer depends on the order of the ids."""
from __future__ import annotations

from release import descendants


def affected_records(parents: dict[str, list[str]], requested) -> set[str]:
    return descendants(parents, requested)
