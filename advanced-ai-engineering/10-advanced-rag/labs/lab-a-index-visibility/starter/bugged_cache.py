"""Result cache in front of lagging replicas. Working code from a release under investigation.

A request names the oldest snapshot it accepts (`min_snapshot`). The cache answers from an
entry if the entry is unexpired and new enough. Otherwise it reads the replica and refills.
In this model a document version doubles as the snapshot id.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Served:
    version: int
    source: str        # "cache" | "replica"
    complete: bool     # the cache claims this answer satisfies min_snapshot


@dataclass(frozen=True)
class Entry:
    version: int
    snapshot: int
    built_at: float


class SnapshotCache:
    def __init__(self, ttl_s: float):
        self.ttl_s = ttl_s
        self.entries: dict[tuple[str, str], Entry] = {}
        self.hits = self.misses = 0

    def invalidate(self, tenant: str, query: str) -> None:
        self.entries.pop((tenant, query), None)

    def get(self, tenant: str, query: str, min_snapshot: int, replica, now: float) -> Served:
        key = (tenant, query)
        entry = self.entries.get(key)
        if entry and now - entry.built_at < self.ttl_s and entry.snapshot >= min_snapshot:
            self.hits += 1
            return Served(entry.version, "cache", True)
        self.misses += 1
        version = replica.read(now)
        self.entries[key] = Entry(version, min_snapshot, now)
        return Served(version, "replica", version >= min_snapshot)
