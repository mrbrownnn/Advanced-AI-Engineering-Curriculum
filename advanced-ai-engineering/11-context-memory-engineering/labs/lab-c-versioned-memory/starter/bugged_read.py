"""A complete read path with one real bug (BREAK). It never returns a record it should not.

Used by experiments/run_lifecycle.py as the design "team_read". Measure what it returns as the
index fills up. Fix it here; tests/test_break.py passes once the bug is gone.
"""
from __future__ import annotations

from memkit import KV, Record, Request


def usable(kv: KV, hit, request: Request, now: int) -> bool:
    rec = kv.get(hit.key)
    return (hit.key[:2] == (request.tenant, request.owner)
            and rec is not None and not rec.deleted and rec.version == hit.version
            and rec.valid_from <= now and (rec.valid_to is None or now < rec.valid_to)
            and (rec.tasks is None or request.task in rec.tasks)
            and all((src := kv.get(key)) is not None and not src.deleted and src.version == version
                    for key, version in rec.derived_from))


def read_memory(kv: KV, view, request: Request, k: int, now: int) -> list[Record]:
    """Up to k usable records for the request, best match first."""
    hits = view.search(request.text, limit=k)
    return [kv.get(h.key) for h in hits if usable(kv, h, request, now)]
