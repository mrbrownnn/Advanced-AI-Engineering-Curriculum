"""Record types, storage and toy similarity for Lab C. Provided; not an exercise.

KV is an in-memory stand-in for a database that offers ONE atomic operation per key: `commit`,
a compare-and-write that also records the operation ID. Everything else is a plain read.
Time is an integer you pass in. Nothing here reads a real clock.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

Key = tuple[str, str, str]          # (tenant, owner, name), for example ("t1", "u1", "pref:indent")


@dataclass(frozen=True)
class Record:
    key: Key
    version: int                                    # increases per key; 1, 2, 3, ... in a fresh store
    value: str | None                               # None for a tombstone
    type: str = "canonical"                         # "canonical" | "semantic" | "procedural" | "summary"
    deleted: bool = False                           # True = tombstone
    reason: str | None = None                       # why it was deleted
    valid_from: int = 0
    valid_to: int | None = None                     # valid while valid_from <= now < valid_to; None = no end
    tx_time: int = 0                                # when the store accepted it
    source: str | None = None                       # event or file it came from
    derived_from: tuple[tuple[Key, int], ...] = ()  # (key, version) of every record it was built from
    tasks: tuple[str, ...] | None = None            # tasks it may be used for; None = any


@dataclass(frozen=True)
class Write:
    op_id: str
    key: Key
    base: int | None                                # version the writer last read; None = "no record existed"
    value: str | None = None
    delete: bool = False
    reason: str | None = None
    type: str = "canonical"
    valid_from: int = 0
    valid_to: int | None = None
    source: str | None = None
    derived_from: tuple[tuple[Key, int], ...] = ()
    tasks: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Outcome:
    decision: str                                   # "ACCEPT" | "REJECT" | "DUPLICATE"
    version: int | None                             # see MemoryStore.write


@dataclass(frozen=True)
class Request:
    tenant: str
    owner: str
    text: str
    task: str = "chat"


@dataclass(frozen=True)
class Hit:
    """What an index returns. `text` is the copy the index holds, which may be out of date."""
    key: Key
    version: int
    score: float
    text: str


class KV:
    def __init__(self):
        self._data: dict[Key, Record] = {}
        self._ops: dict[tuple[Key, str], tuple[Outcome, int]] = {}
        self.changes: list[Record] = []             # change feed: every committed record, in commit order
        self.version_floor = 0                      # highest version of any record ever removed from this store

    def get(self, key: Key) -> Record | None:
        return self._data.get(key)

    def recorded(self, key: Key, op_id: str) -> Outcome | None:
        """Outcome stored for this operation ID on this key, if it has not expired."""
        hit = self._ops.get((key, op_id))
        return hit[0] if hit else None

    def commit(self, record: Record, expected: int | None, op_id: str, outcome: Outcome) -> bool:
        """Atomic. Write record and record op_id, only if the stored version is still `expected`
        (None = no record) and op_id is not recorded for the key. Otherwise change nothing, return False."""
        cur = self._data.get(record.key)
        if (cur.version if cur else None) != expected or (record.key, op_id) in self._ops:
            return False
        self._data[record.key] = record
        self._ops[(record.key, op_id)] = (outcome, record.tx_time)
        self.changes.append(record)
        return True

    def put(self, record: Record) -> None:
        """Unconditional write. Only the last-writer-wins baseline uses it."""
        self._data[record.key] = record
        self.changes.append(record)

    def remove(self, key: Key, expected: int) -> bool:
        """Atomic physical removal, only if the stored version is still `expected`."""
        cur = self._data.get(key)
        if cur is None or cur.version != expected:
            return False
        del self._data[key]
        self.version_floor = max(self.version_floor, cur.version)
        return True

    def expire_ops(self, before: int) -> None:
        """Forget operation IDs recorded before this time."""
        self._ops = {k: v for k, v in self._ops.items() if v[1] >= before}

    def records(self) -> list[Record]:
        return list(self._data.values())


def index_text(record: Record) -> str:
    return f"{record.key[2]} {record.value}"


def similarity(query: str, text: str) -> float:
    """Toy relevance: share of the query's words that occur in the text. 0.0 to 1.0."""
    q, t = (set(re.findall(r"[a-z0-9]+", s.lower())) for s in (query, text))
    return len(q & t) / len(q) if q else 0.0
