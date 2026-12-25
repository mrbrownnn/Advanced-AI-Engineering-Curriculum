"""Versioned change ledger (Lesson 10.2). You write all three functions.

Decisions are the strings "ACCEPT", "DUPLICATE", "STALE", "CONFLICT".
Provided types (see fixtures/substrate.py): Event, Record, KV.
"""
from __future__ import annotations

from substrate import KV, Event, Record  # noqa: F401


def decide(stored: Record | None, event: Event) -> str:
    """Apply the Lesson 10.2 acceptance table. Pure function: no writes.

    "create" and "upsert" are the same operation here, because the stored record only
    says live or tombstone. A delete is the other operation.
    """
    raise NotImplementedError("HINT: compare versions first; look at op and hash only when versions are equal")


def apply_event(kv: KV, event: Event, now: float) -> str:
    """Decide `event` against kv and make the result durable. Return the decision.

    - ACCEPT writes Record(version, content_hash, "live" or "tombstone", decided_at=now).
    - Every other decision writes nothing.
    - Another worker may write the same doc_id between any two calls you make on kv.
      The returned decision must be true for the state your write was based on.
    """
    raise NotImplementedError("HINT: which KV method refuses to write when the record changed after you read it?")


def collect_tombstones(stores: dict[str, KV], now: float, retention_s: float) -> list[str]:
    """Physically remove expired tombstones; return the removed doc_ids, sorted.

    A doc_id is collectable only if EVERY store holds a tombstone for it, all with the
    same version, and each one was decided at least retention_s seconds ago.
    Collectable records are removed from all stores. Others are left alone everywhere.
    """
    raise NotImplementedError("HINT: a store that never applied the delete can still serve the document")
