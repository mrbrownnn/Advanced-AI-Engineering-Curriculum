"""Versioned memory: conditional writes, tombstones, convergent views, collection (Lesson 11.4).

Fill the functions that raise NotImplementedError. Record types and the storage engine are in fixtures/memkit.py.
"""
from __future__ import annotations

from memkit import Hit, Key, KV, Outcome, Record, Write, index_text, similarity  # noqa: F401


class MemoryStore:
    def __init__(self, kv: KV):
        self.kv = kv

    def read(self, key: Key) -> Record | None:
        """The stored record, tombstones included. A writer takes its base version from here."""
        return self.kv.get(key)

    def write(self, w: Write, now: int) -> Outcome:
        """Apply the Lesson 11.4 write rule.

        (a) op_id already recorded for this key -> DUPLICATE, with the version it produced then.
        (b) base equals the stored version (None = no record) -> ACCEPT, stored as version + 1
            (the first version is 1 in a fresh store). Outcome.version is the new version.
            A key must never use the same version number twice, also not after collect() removed
            it and it is created again. kv.version_floor is the highest version ever removed.
        (c) otherwise -> REJECT, with the version that is stored now (None = no record).
        Only accepted writes are recorded, so a rejected writer may retry after reading again.

        A delete stores a tombstone: deleted=True, the reason kept, and no value, source,
        derived_from or tasks, because the deleted content must be gone. It has its own version.
        The new record has tx_time = now and copies the other fields of the write.

        Another writer may act between any two calls you make on self.kv. Only kv.commit is atomic.
        When it returns False, look again and answer according to what you find.
        """
        raise NotImplementedError('HINT: which rule comes first, (a) or (b)? And what may have happened when commit returns False?')

    def collect(self, key: Key, views: list["View"], now: int, redelivery_window: int) -> str:
        """Physically remove a tombstone if that is safe. Return what happened:

        "not_a_tombstone"  no record, or a live one
        "window_open"      fewer than redelivery_window time units since the tombstone was accepted
        "view_behind"      some view does not report a version >= the tombstone's (never seen counts as behind)
        "changed"          the record changed before it could be removed
        "collected"        removed
        Check in this order.
        """
        raise NotImplementedError('HINT: what could still arrive and bring the value back, from the write path and from the feed?')


class View:
    """A derived copy fed by the change feed: an index, replica or cache.

    The feed may deliver a record twice, late, or in any order.
    """

    def __init__(self, name: str = "index"):
        self.name = name
        self._versions: dict[Key, int] = {}      # highest version applied, tombstones included
        self._texts: dict[Key, str] = {}         # searchable text of live records only

    def version(self, key: Key) -> int | None:
        return self._versions.get(key)

    def apply(self, record: Record) -> None:
        """Apply one record from the feed.

        After every record has been delivered at least once, in any order, the view must equal the
        newest state: the latest version of each key, no text for a tombstone. Use index_text(record).
        """
        raise NotImplementedError('HINT: after a tombstone removes the text, what stops an older record that arrives later?')

    def search(self, query: str, limit: int | None = None) -> list[Hit]:
        """Hits with similarity > 0, best first, ties by key. No access or validity checks. Provided."""
        hits = [Hit(k, self._versions[k], similarity(query, t), t) for k, t in self._texts.items()]
        hits = sorted((h for h in hits if h.score > 0), key=lambda h: (-h.score, h.key))
        return hits if limit is None else hits[:limit]
