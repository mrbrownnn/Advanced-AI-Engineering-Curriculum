"""Semantic cache: reuse an answer when a new query embeds close to an old one."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Entry:
    tenant: str
    vector: np.ndarray
    answer: int
    created_s: float


class SemanticCache:
    """Cosine-similarity cache. Vectors must be unit length.

    An entry may be served only to its own tenant and only while the answer is at
    most ttl_s old.
    """

    def __init__(self, threshold: float, ttl_s: float):
        self.threshold, self.ttl_s = threshold, ttl_s
        self._entries: dict[str, list[Entry]] = {}

    def lookup(self, tenant: str, vector: np.ndarray, now: float) -> Entry | None:
        live = [e for e in self._entries.get(tenant, []) if now - e.created_s <= self.ttl_s]
        self._entries[tenant] = live
        if not live:
            return None
        scores = np.stack([e.vector for e in live]) @ vector
        best = int(np.argmax(scores))
        if scores[best] < self.threshold:
            return None
        live[best].created_s = now
        return live[best]

    def insert(self, tenant: str, vector: np.ndarray, answer: int, now: float) -> None:
        self._entries.setdefault(tenant, []).append(Entry(tenant, vector, answer, now))

    def __len__(self) -> int:
        return sum(len(v) for v in self._entries.values())
