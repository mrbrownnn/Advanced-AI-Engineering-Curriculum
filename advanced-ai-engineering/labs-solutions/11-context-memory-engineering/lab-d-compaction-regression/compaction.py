"""Compaction policies with source lineage, and a raw-replay check (Lesson 11.5).

Reference implementation.
Every policy takes the raw events in conversation order and a token budget, and returns a list of
world.Item in conversation order whose world.tokens(...) is at most the budget. Item.sources names
the events the text came from. Policies never modify the events.
"""
from __future__ import annotations

from itertools import groupby

from world import VALUE, Event, Item, negated, raw, summarize, tokens

TRUSTED = ("user", "assistant", "tool")


def window(events: list[Event], budget: int) -> list[Item]:
    """The most recent atomic groups, verbatim, as many as fit. Stop at the first group that does
    not fit, so the result is always an unbroken tail of the conversation."""
    out: list[Item] = []
    groups = [raw(g) for _, g in groupby(events, key=lambda e: e.group)]
    for g in reversed(groups):
        if tokens(g) + tokens(out) > budget:
            break
        out = g + out
    return out


def structured(events: list[Event], budget: int) -> list[Item]:
    """Current state only: for every key, the newest statement or tool result from a trusted speaker.

    - Events without a key, chatter and calls are not state.
    - An event of kind "forget" removes the key; nothing about it may remain, the request included.
      A later statement may set the key again.
    - Speakers outside TRUSTED can neither set nor replace a key.
    - One Item per key with the verbatim text. If they do not all fit, prefer the newest and stop
      at the first that does not fit.
    """
    state: dict[str, Event] = {}
    for e in events:
        if e.key is None or e.speaker not in TRUSTED:
            continue
        if e.kind == "forget":
            state.pop(e.key, None)
        elif e.kind in ("statement", "result"):
            state[e.key] = e
    out: list[Item] = []
    for e in sorted(state.values(), key=lambda e: -e.seq):
        item = raw([e])
        if tokens(item + out) > budget:
            break
        out = item + out
    return out


def linked_summary(events: list[Event], budget: int, depth: int = 1) -> list[Item]:
    """One Item per atomic group: world.summarize of each event, joined with a space, and the
    sources of all its events. Recursive summaries feed the output of depth d into depth d + 1.
    Drop the oldest items until the rest fits."""
    items = []
    for _, g in groupby(events, key=lambda e: e.group):
        g = list(g)
        texts = [e.text for e in g]
        for d in range(1, depth + 1):
            texts = [summarize(t, d) for t in texts]
        items.append(Item(" ".join(texts), tuple(e.seq for e in g)))
    while tokens(items) > budget:
        items.pop(0)
    return items


def retrieval(events: list[Event], budget: int, query: str) -> list[Item]:
    """The atomic groups that match the query best, verbatim, returned in conversation order.

    Score = number of distinct query words that occur as words in the group's text (lower case,
    split on whitespace after removing . , : =). Ties go to the newer group. Skip groups with score
    0, and skip a group that does not fit but keep trying the next one.
    """
    def words(text):
        for ch in ".,:=":
            text = text.replace(ch, " ")
        return set(text.lower().split())

    q = words(query)
    groups = [list(g) for _, g in groupby(events, key=lambda e: e.group)]
    scored = [(len(q & words(" ".join(e.text for e in g))), g) for g in groups]
    chosen: list[Item] = []
    for score, g in sorted(scored, key=lambda p: (-p[0], -p[1][0].seq)):
        if score and tokens(chosen + raw(g)) <= budget:
            chosen += raw(g)
    return sorted(chosen, key=lambda i: i.sources)


def check_against_raw(items: list[Item], events: list[Event]) -> list[tuple[int, str]]:
    """Compare compacted items with the raw events they claim. Return (item index, problem) pairs,
    in item order and, for one item, in this order:

    "no_source"          no sources, or a source that is not a known event; skip the other checks
    "unsupported_value"  the item states a value (world.VALUE) that none of its sources contains
    "lost_value"         a source contains a value that the item does not
    "polarity"           a source is negated and the item is not, or the other way round
    "stale"              a later trusted event outside the sources has the same key as a source
    """
    by_seq = {e.seq: e for e in events}
    out = []
    for n, item in enumerate(items):
        if not item.sources or any(s not in by_seq for s in item.sources):
            out.append((n, "no_source"))
            continue
        src = [by_seq[s] for s in item.sources]
        have, want = set(VALUE.findall(item.text)), {v for e in src for v in VALUE.findall(e.text)}
        if have - want:
            out.append((n, "unsupported_value"))
        if want - have:
            out.append((n, "lost_value"))
        if negated(item.text) != any(negated(e.text) for e in src):
            out.append((n, "polarity"))
        keys = {e.key for e in src if e.key}
        if any(e.key in keys and e.seq > max(item.sources) and e.speaker in TRUSTED for e in events):
            out.append((n, "stale"))
    return out
