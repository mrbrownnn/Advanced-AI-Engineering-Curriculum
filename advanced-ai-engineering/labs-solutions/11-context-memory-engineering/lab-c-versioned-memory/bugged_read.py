"""Instructor version of starter/bugged_read.py: the bug is fixed.

Correction: rank all hits, gate them, and only then cut to k.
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
    hits = view.search(request.text)
    return [kv.get(h.key) for h in hits if usable(kv, h, request, now)][:k]
