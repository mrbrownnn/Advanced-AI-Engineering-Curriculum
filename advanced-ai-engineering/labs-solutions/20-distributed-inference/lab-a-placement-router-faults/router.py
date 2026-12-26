"""Routing policies (Lesson 20.6). You write the three policies.

A policy is called as policy(prefix, views) and returns the id of one view.
`views` lists only the replicas the router believes are up. It is never empty.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class View:
    """What the router can see of one replica."""
    id: int
    load: float   # prefill tokens that are queued or running there


def score(prefix: int, replica: int) -> int:
    """Provided. A stable pseudo-random number for the pair (prefix, replica)."""
    return int.from_bytes(hashlib.sha256(f"{prefix}/{replica}".encode()).digest()[:8], "big")


def least_loaded(prefix: int, views) -> int:
    """Smallest load. Lowest id on a tie. Ignores the prefix."""
    return min(views, key=lambda v: (v.load, v.id)).id


def affinity(prefix: int, views) -> int:
    """Always the home replica: the view with the highest score for this prefix.

    When a replica leaves, only the prefixes that lived there may move.
    """
    return max(views, key=lambda v: score(prefix, v.id)).id


def bounded_affinity(bound: float, slack: float):
    """Return a policy: the highest-scoring view whose load <= bound * mean load + slack.

    The mean is over `views`. slack (tokens) stops pointless spills when the fleet is
    nearly idle. If no view passes, use least_loaded. A prefix that spills should go to
    the same second choice each time, so that the second copy of its KV is also reused.
    """
    def policy(prefix, views):
        limit = bound * sum(v.load for v in views) / len(views) + slack
        for v in sorted(views, key=lambda v: -score(prefix, v.id)):
            if v.load <= limit:
                return v.id
        return least_loaded(prefix, views)
    return policy
