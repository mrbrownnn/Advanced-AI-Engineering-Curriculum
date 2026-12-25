"""Category budgets, atomic groups and the admission gate (Lesson 11.1).

Fill the functions that raise NotImplementedError.
Vocabulary: a *unit* is the smallest thing that may be dropped (one evidence chunk, one atomic
history group). A category holds units. Units are kept or dropped whole.
"""
from __future__ import annotations

from dataclasses import dataclass, field  # noqa: F401

from counting import ceil_tokens  # noqa: F401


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
    raise NotImplementedError('HINT: one assistant message can open several calls; the group closes only when the results stop')


def protocol_violations(messages: list[dict]) -> list[str]:
    """Problems that make a tool-calling history invalid, in message order; [] when valid.

    "orphan_result:<id>"  a tool result with no earlier unanswered call of that id
    "missing_result:<id>" a call still unanswered when the next non-tool message, or the end, comes
    """
    raise NotImplementedError('HINT: walk once and remember which calls are still open; when is it too late to answer one?')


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
    raise NotImplementedError('HINT: every drop changes the placed total AND the margin; which loop condition sees both?')
