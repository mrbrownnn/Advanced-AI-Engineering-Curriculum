"""Simpler designs to compare against. Provided. The hypothesis says that each one fails somewhere."""
from __future__ import annotations

from memkit import KV, Outcome, Record, Write


class LastWriterWins:
    """Unconditional write: no base check and no operation IDs."""

    def __init__(self, kv: KV):
        self.kv = kv

    def read(self, key):
        return self.kv.get(key)

    def write(self, w: Write, now: int) -> Outcome:
        cur = self.kv.get(w.key)
        version = (cur.version if cur else 0) + 1
        self.kv.put(Record(w.key, version, None if w.delete else w.value, type=w.type, deleted=w.delete, reason=w.reason,
                           valid_from=w.valid_from, valid_to=w.valid_to, tx_time=now, source=w.source,
                           derived_from=() if w.delete else w.derived_from, tasks=w.tasks))
        return Outcome("ACCEPT", version)


def similarity_only(view, request, k: int) -> list[tuple]:
    """Trust the index: return (key, text) of the k best matches, no checks."""
    return [(h.key, h.text) for h in view.search(request.text, limit=k)]


def owner_filter_only(view, request, k: int) -> list[tuple]:
    """Filter by owner, then trust the text in the index. Used with primary-store-only deletion."""
    hits = [h for h in view.search(request.text) if h.key[:2] == (request.tenant, request.owner)]
    return [(h.key, h.text) for h in hits[:k]]
