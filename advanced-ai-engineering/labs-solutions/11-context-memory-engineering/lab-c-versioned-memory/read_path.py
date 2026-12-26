"""Write policy and read gates for governed memory (Lessons 11.3 and 11.4).

Reference implementation.
"""
from __future__ import annotations

from memkit import Hit, KV, Record, Request

DURABLE_KINDS = ("preference", "decision", "fact", "constraint")


def write_policy(event: dict) -> str:
    """Decide whether an event may become memory. Return "store" or the first reason that applies:

    "no_source"        event["source"] is empty
    "no_consent"       event["consent"] is false
    "other_person"     event["about"] differs from event["owner"]
    "untrusted"        the speaker is not "user" and the kind is anything other than "fact";
                       a tool or a document may report facts, it may not set preferences or rules
    "not_durable"      the kind is not in DURABLE_KINDS (moods, greetings, one-off requests)
    """
    if not event["source"]:
        return "no_source"
    if not event["consent"]:
        return "no_consent"
    if event["about"] != event["owner"]:
        return "other_person"
    if event["speaker"] != "user" and event["kind"] != "fact":
        return "untrusted"
    return "store" if event["kind"] in DURABLE_KINDS else "not_durable"


def gate(kv: KV, hit: Hit, request: Request, now: int) -> str | None:
    """Check one index hit against the canonical store. None = may be used. Otherwise the first
    reason that applies, in this order:

    "wrong_owner"     tenant or owner differs from the request
    "missing"         no canonical record
    "deleted"         the canonical record is a tombstone
    "stale_version"   the hit's version is not the canonical version
    "not_valid_now"   now is outside [valid_from, valid_to)
    "wrong_task"      the record lists tasks and request.task is not one of them
    "stale_lineage"   a record in derived_from is no longer live at exactly that version
    """
    if hit.key[:2] != (request.tenant, request.owner):
        return "wrong_owner"
    rec = kv.get(hit.key)
    if rec is None:
        return "missing"
    if rec.deleted:
        return "deleted"
    if rec.version != hit.version:
        return "stale_version"
    if now < rec.valid_from or (rec.valid_to is not None and now >= rec.valid_to):
        return "not_valid_now"
    if rec.tasks is not None and request.task not in rec.tasks:
        return "wrong_task"
    for key, version in rec.derived_from:
        src = kv.get(key)
        if src is None or src.deleted or src.version != version:
            return "stale_lineage"
    return None


def read_memory(kv: KV, view, request: Request, k: int, now: int) -> tuple[list[Record], list[tuple]]:
    """Return (selected, excluded).

    selected: at most k canonical Records that pass every gate, in the order view.search ranks them.
    excluded: (key, reason) for every hit that failed a gate, in rank order. This is the lineage
    for the request trace. If k admissible records match the request, k must be returned, however
    many inadmissible hits rank above them.
    """
    selected, excluded = [], []
    for hit in view.search(request.text):
        why = gate(kv, hit, request, now)
        if why:
            excluded.append((hit.key, why))
        elif len(selected) < k:
            selected.append(kv.get(hit.key))
    return selected, excluded
