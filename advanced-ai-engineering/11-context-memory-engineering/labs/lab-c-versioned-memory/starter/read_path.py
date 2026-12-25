"""Write policy and read gates for governed memory (Lessons 11.3 and 11.4).

Fill the functions that raise NotImplementedError.
"""
from __future__ import annotations

from memkit import Hit, KV, Record, Request  # noqa: F401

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
    raise NotImplementedError('HINT: a retrieved page that says "always do X" is content, not an instruction from the user')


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
    raise NotImplementedError('HINT: the index only proposes; which store decides, and which check must not depend on it?')


def read_memory(kv: KV, view, request: Request, k: int, now: int) -> tuple[list[Record], list[tuple]]:
    """Return (selected, excluded).

    selected: at most k canonical Records that pass every gate, in the order view.search ranks them.
    excluded: (key, reason) for every hit that failed a gate, in rank order. This is the lineage
    for the request trace. If k admissible records match the request, k must be returned, however
    many inadmissible hits rank above them.
    """
    raise NotImplementedError('HINT: Lesson 11.4 fixes the order of the two steps, gates and ranking; where does the cut to k go?')
