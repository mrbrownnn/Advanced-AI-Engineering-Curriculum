"""Compaction policies with source lineage, and a raw-replay check (Lesson 11.5).

Fill the functions that raise NotImplementedError.
Every policy takes the raw events in conversation order and a token budget, and returns a list of
world.Item in conversation order whose world.tokens(...) is at most the budget. Item.sources names
the events the text came from. Policies never modify the events.
"""
from __future__ import annotations

from itertools import groupby  # noqa: F401

from world import VALUE, Event, Item, negated, raw, summarize, tokens  # noqa: F401

TRUSTED = ("user", "assistant", "tool")


def window(events: list[Event], budget: int) -> list[Item]:
    """The most recent atomic groups, verbatim, as many as fit. Stop at the first group that does
    not fit, so the result is always an unbroken tail of the conversation."""
    raise NotImplementedError('HINT: Event.group tells you what must stay together')


def structured(events: list[Event], budget: int) -> list[Item]:
    """Current state only: for every key, the newest statement or tool result from a trusted speaker.

    - Events without a key, chatter and calls are not state.
    - An event of kind "forget" removes the key; nothing about it may remain, the request included.
      A later statement may set the key again.
    - Speakers outside TRUSTED can neither set nor replace a key.
    - One Item per key with the verbatim text. If they do not all fit, prefer the newest and stop
      at the first that does not fit.
    """
    raise NotImplementedError('HINT: replay the events in order into a dict; what does each kind of event do to it?')


def linked_summary(events: list[Event], budget: int, depth: int = 1) -> list[Item]:
    """One Item per atomic group: world.summarize of each event, joined with a space, and the
    sources of all its events. Recursive summaries feed the output of depth d into depth d + 1.
    Drop the oldest items until the rest fits."""
    raise NotImplementedError('HINT: at depth 2 the input is the summary from depth 1, not the raw text; the sources stay raw')


def retrieval(events: list[Event], budget: int, query: str) -> list[Item]:
    """The atomic groups that match the query best, verbatim, returned in conversation order.

    Score = number of distinct query words that occur as words in the group's text (lower case,
    split on whitespace after removing . , : =). Ties go to the newer group. Skip groups with score
    0, and skip a group that does not fit but keep trying the next one.
    """
    raise NotImplementedError('HINT: choose by score, but give the reader the lines in time order. Why does the order matter?')


def check_against_raw(items: list[Item], events: list[Event]) -> list[tuple[int, str]]:
    """Compare compacted items with the raw events they claim. Return (item index, problem) pairs,
    in item order and, for one item, in this order:

    "no_source"          no sources, or a source that is not a known event; skip the other checks
    "unsupported_value"  the item states a value (world.VALUE) that none of its sources contains
    "lost_value"         a source contains a value that the item does not
    "polarity"           a source is negated and the item is not, or the other way round
    "stale"              a later trusted event outside the sources has the same key as a source
    """
    raise NotImplementedError('HINT: which of these can you find from the item alone, and which need the raw events?')
