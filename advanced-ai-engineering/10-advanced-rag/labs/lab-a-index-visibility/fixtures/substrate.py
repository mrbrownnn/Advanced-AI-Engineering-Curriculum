"""Provided plumbing for Lab A: events, a conditional-write store, representations, replicas.

Everything here is a synthetic simulation driven by a clock you pass in (`now`, seconds).
Nothing in this file needs editing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Event:
    """One source change. `seq` orders all events; `version` orders changes of one doc_id."""
    seq: int
    op: str                      # "create" | "upsert" | "delete"
    doc_id: str
    version: int
    content_hash: str | None     # None for deletes


@dataclass(frozen=True)
class Record:
    version: int
    content_hash: str | None
    state: str                   # "live" | "tombstone"
    decided_at: float            # seconds


class KV:
    """One representation's record store, keyed by doc_id.

    read() returns (record, etag). Every successful write changes the etag, and an
    etag value is never used twice, even after a record is removed. etag 0 means "no record".
    interleave(fn) runs fn once, just before the next write attempt. Tests use it to let
    a second worker act in the gap between your read and your write.
    """

    def __init__(self):
        self._data: dict[str, tuple[Record, int]] = {}
        self._next_etag = 1
        self._gap: Callable[[], None] | None = None
        self.writes = 0

    def read(self, doc_id: str) -> tuple[Record | None, int]:
        return self._data.get(doc_id, (None, 0))

    def keys(self) -> list[str]:
        return sorted(self._data)

    def interleave(self, fn: Callable[[], None]) -> None:
        self._gap = fn

    def _run_gap(self) -> None:
        fn, self._gap = self._gap, None
        if fn:
            fn()

    def compare_and_set(self, doc_id: str, expected_etag: int, record: Record) -> bool:
        """Write only if the etag is still expected_etag. Returns False if it lost the race."""
        self._run_gap()
        if self.read(doc_id)[1] != expected_etag:
            return False
        self._store(doc_id, record)
        return True

    def put(self, doc_id: str, record: Record) -> None:
        """Unconditional write."""
        self._run_gap()
        self._store(doc_id, record)

    def remove(self, doc_id: str, expected_etag: int) -> bool:
        """Physically remove the record if the etag still matches."""
        self._run_gap()
        if self.read(doc_id)[1] != expected_etag:
            return False
        del self._data[doc_id]
        return True

    def _store(self, doc_id, record):
        self._data[doc_id] = (record, self._next_etag)
        self._next_etag += 1
        self.writes += 1


@dataclass(frozen=True)
class Hit:
    version: int
    seq: int                     # source sequence number that produced this version


class Representation:
    """Searchable state of one representation (lexical, vector, ...).

    decided:  sequence numbers decided AND visible here. May have holes.
    retains:  True if older generations can still be read (get(..., at=S) works).
    """

    def __init__(self, name: str, retains: bool = False):
        self.name, self.retains = name, retains
        self.decided: set[int] = set()
        self._history: dict[str, list[tuple[int, int, str]]] = {}

    def accept(self, seq: int, doc_id: str, version: int, state: str = "live") -> None:
        self.decided.add(seq)
        self._history.setdefault(doc_id, []).append((seq, version, state))
        self._history[doc_id].sort()

    def skip(self, seq: int) -> None:
        """The event was decided without a write (duplicate, stale, conflict)."""
        self.decided.add(seq)

    def latest(self, doc_id: str) -> Hit | None:
        return self._pick(self._history.get(doc_id, []))

    def get(self, doc_id: str, at: int) -> Hit | None:
        """State as of sequence `at`. Only for representations that retain generations."""
        if not self.retains:
            raise LookupError(f"{self.name} keeps only the latest version")
        return self._pick([h for h in self._history.get(doc_id, []) if h[0] <= at])

    @staticmethod
    def _pick(rows) -> Hit | None:
        if not rows or rows[-1][2] == "tombstone":
            return None
        return Hit(version=rows[-1][1], seq=rows[-1][0])


class Replica:
    """A read replica for one document: `timeline` is [(visible_at_s, version), ...]."""

    def __init__(self, name: str, timeline: list[tuple[float, int]]):
        self.name, self.timeline = name, sorted(timeline)

    def read(self, now: float) -> int:
        """Version visible on this replica at `now`. Here version doubles as the snapshot id."""
        return [v for t, v in self.timeline if t <= now][-1]


def last_writer_wins(kv: KV, event: Event, now: float) -> str:
    """Baseline 1: the arriving event always overwrites."""
    kv.put(event.doc_id, _as_record(event, now))
    return "ACCEPT"


def check_then_write(kv: KV, event: Event, now: float, decide) -> str:
    """Baseline 2: right decision rule, but the read and the write are separate steps."""
    stored, _ = kv.read(event.doc_id)
    decision = decide(stored, event)
    if decision == "ACCEPT":
        kv.put(event.doc_id, _as_record(event, now))
    return decision


def _as_record(event: Event, now: float) -> Record:
    state = "tombstone" if event.op == "delete" else "live"
    return Record(event.version, event.content_hash, state, now)
