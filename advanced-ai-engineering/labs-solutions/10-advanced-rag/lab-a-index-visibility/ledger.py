"""Reference for Lab A: acceptance rule, atomic apply, tombstone collection."""
from __future__ import annotations

from substrate import KV, Event, Record


def decide(stored: Record | None, event: Event) -> str:
    if stored is None or event.version > stored.version:
        return "ACCEPT"
    if event.version < stored.version:
        return "STALE"
    state = "tombstone" if event.op == "delete" else "live"
    same = state == stored.state and event.content_hash == stored.content_hash
    return "DUPLICATE" if same else "CONFLICT"


def apply_event(kv: KV, event: Event, now: float) -> str:
    state = "tombstone" if event.op == "delete" else "live"
    record = Record(event.version, event.content_hash, state, now)
    while True:
        stored, etag = kv.read(event.doc_id)
        decision = decide(stored, event)
        if decision != "ACCEPT" or kv.compare_and_set(event.doc_id, etag, record):
            return decision


def collect_tombstones(stores: dict[str, KV], now: float, retention_s: float) -> list[str]:
    removed = []
    for doc_id in sorted({k for kv in stores.values() for k in kv.keys()}):
        found = [(kv, *kv.read(doc_id)) for kv in stores.values()]
        records = [r for _, r, _ in found]
        if any(r is None or r.state != "tombstone" or now - r.decided_at < retention_s for r in records):
            continue
        if len({r.version for r in records}) != 1:
            continue
        for kv, _, etag in found:
            kv.remove(doc_id, etag)
        removed.append(doc_id)
    return removed
