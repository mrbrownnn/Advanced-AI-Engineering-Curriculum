"""Category budgets, atomic groups and the admission gate (Lesson 11.1).

Reference implementation.
Vocabulary: a *unit* is the smallest thing that may be dropped (one evidence chunk, one atomic
history group). A category holds units. Units are kept or dropped whole.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from counting import ceil_tokens


@dataclass(frozen=True)
class Unit:
    id: str
    tokens: int


@dataclass
class Category:
    name: str
    priority: int                   # 0 is never dropped; larger numbers are dropped earlier
    units: list[Unit]
    cap: int | None = None          # tokens
    drop_from: str = "last"         # "last": drop the final unit first (evidence, best rank first)
                                    # "first": drop the leading unit first (history, oldest first)
    undercount: float = 0.0         # margin rate; 0.0 means the count is exact
    min_units: int = 0              # never drop below this many units (for example, recent turns)


@dataclass(frozen=True)
class Limits:
    """combined covers input + output. input and output are separate limits. None = not declared."""
    combined: int | None = None
    input: int | None = None
    output: int | None = None

    def input_room(self, reserve: int) -> int:
        """Tokens available to input after the reserve is set aside. Provided."""
        rooms = []
        if self.combined is not None:
            rooms.append(self.combined - reserve)
        if self.input is not None:
            rooms.append(self.input)
        if not rooms:
            raise ValueError("declare a combined limit or an input limit")
        return min(rooms)


@dataclass
class Decision:
    admitted: bool
    reason: str                     # see admit()
    placed: dict[str, int]          # category -> tokens
    placed_ids: dict[str, list[str]]
    dropped_ids: list[str]          # in the order they were dropped
    margin: int
    reserve: int                    # exactly the reserve that was requested
    unallocated: int                # input room - placed - margin; negative when not admitted for space
    notes: list[str] = field(default_factory=list)


def atomic_groups(messages: list[dict]) -> list[list[dict]]:
    """Split a history into groups that must be kept or dropped whole, oldest first.

    An assistant message with tool_calls and all the tool results that answer it form one group,
    also when it made several calls. Every other message is its own group. Raise ValueError for a
    tool result that does not answer a call in the group directly before it.
    Joining the groups must give back the original list.
    """
    groups: list[list[dict]] = []
    open_ids: set[str] = set()
    for m in messages:
        if m["role"] == "tool":
            if m.get("tool_call_id") not in open_ids:
                raise ValueError(f"tool result {m.get('tool_call_id')!r} has no matching call")
            open_ids.discard(m["tool_call_id"])
            groups[-1].append(m)
        else:
            groups.append([m])
            open_ids = {c["id"] for c in m.get("tool_calls", [])}
    return groups


def protocol_violations(messages: list[dict]) -> list[str]:
    """Problems that make a tool-calling history invalid, in message order; [] when valid.

    "orphan_result:<id>"  a tool result with no earlier unanswered call of that id
    "missing_result:<id>" a call still unanswered when the next non-tool message, or the end, comes
    """
    out: list[str] = []
    open_ids: list[str] = []
    for m in messages:
        if m["role"] == "tool":
            if m.get("tool_call_id") in open_ids:
                open_ids.remove(m["tool_call_id"])
            else:
                out.append(f"orphan_result:{m.get('tool_call_id')}")
        else:
            out += [f"missing_result:{i}" for i in open_ids]
            open_ids = [c["id"] for c in m.get("tool_calls", [])]
    return out + [f"missing_result:{i}" for i in open_ids]


def admit(categories: list[Category], limits: Limits, reserve: int) -> Decision:
    """Decide whether the request fits, dropping whole units when it does not.

    Follow the Lesson 11.1 diagram. "Room" is limits.input_room(reserve).
    1. If limits.output is declared and reserve exceeds it: reject, "reserve_exceeds_output_limit".
       Never change the reserve.
    2. If the requested input exceeds the room, enforce caps. If it fits, leave the caps alone.
    3. While placed + margin exceeds the room, drop one more unit, then recompute the margin.
       The margin is the sum over categories of ceil_tokens(undercount, placed tokens).
    Drop order in steps 2 and 3: largest priority number first; for equal priorities, the category
    listed later first. Inside a category follow drop_from. Priority 0 and min_units are hard: if a
    cap cannot be met because of them, reject with "cap_unreachable"; if step 3 runs out of units,
    reject with "over_limit". Otherwise admit with reason "ok".

    A rejected Decision carries the ledger as it stood at that point. Do not modify the inputs.
    """
    room = limits.input_room(reserve)
    kept = {c.name: list(c.units) for c in categories}
    dropped: list[str] = []
    order = [c for _, c in sorted(enumerate(categories), key=lambda p: (-p[1].priority, -p[0]))]

    def size(c):
        return sum(u.tokens for u in kept[c.name])

    def margin():
        return sum(ceil_tokens(c.undercount, size(c)) for c in categories)

    def placed():
        return sum(size(c) for c in categories)

    def can_drop(c):
        return c.priority > 0 and len(kept[c.name]) > c.min_units

    def drop(c):
        dropped.append(kept[c.name].pop(0 if c.drop_from == "first" else -1).id)

    def decide(ok, reason):
        return Decision(ok, reason, {c.name: size(c) for c in categories},
                        {n: [u.id for u in us] for n, us in kept.items()},
                        dropped, margin(), reserve, room - placed() - margin())

    if limits.output is not None and reserve > limits.output:
        return decide(False, "reserve_exceeds_output_limit")
    if placed() > room:
        for c in order:
            while c.cap is not None and size(c) > c.cap:
                if not can_drop(c):
                    return decide(False, "cap_unreachable")
                drop(c)
    while placed() + margin() > room:
        victim = next((c for c in order if can_drop(c)), None)
        if victim is None:
            return decide(False, "over_limit")
        drop(victim)
    return decide(True, "ok")
