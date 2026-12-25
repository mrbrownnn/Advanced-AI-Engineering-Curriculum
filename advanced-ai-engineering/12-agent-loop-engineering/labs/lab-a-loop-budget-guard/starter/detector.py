"""Stop policies (Lesson 12.4). A policy sees one StepView per controller turn."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StepView:
    signature: str     # what was proposed: see action_signature
    data: str          # text that came back ("" for a rejected proposal)
    subgoals: int      # subgoals confirmed by the environment
    version: int       # environment state version
    call_id: str = ""  # unique per call
    t_s: float = 0.0   # arrival time


def action_signature(tool: str | None, args: dict, kind: str = "call_tool") -> str:
    """Canonical text for an action. Equal actions give equal text, whatever the
    order of keys in args. Different kind, tool or args give different text."""
    raise NotImplementedError("HINT: canonical JSON")


class NoDetector:
    """Baseline: never stops. The step cap in the budget is the only bound."""

    def observe(self, step: StepView) -> str | None:
        return None


class RepeatCounter:
    """Baseline: stops after `limit` consecutive turns with the same action signature."""

    def __init__(self, limit: int):
        self.limit, self._last, self._count = limit, None, 0

    def observe(self, step: StepView) -> str | None:
        self._count = self._count + 1 if step.signature == self._last else 1
        self._last = step.signature
        return "repeat" if self._count >= self.limit else None


class StateDeltaDetector:
    """Stops when the environment stops changing, not when the action repeats.

    Verified progress on a turn means: (subgoals, version) is greater than the
    best pair seen so far in the episode, compared as a tuple. The episode starts
    at best = (0, 0). Going back to an earlier state is not progress.

    On verified progress, forget the flat turns seen so far. Otherwise the turn is
    flat, and it is a *repeat* if an earlier turn since the last progress had the
    same action and brought back the same content.

    observe returns:
        "cycle"        after `window` consecutive flat turns that are all repeats
        "no_progress"  after `patience` consecutive flat turns of any kind
        None           otherwise
    If both apply on the same turn, return "cycle".
    """

    def __init__(self, window: int, patience: int):
        if window < 1 or patience < 1:
            raise ValueError("window and patience must be >= 1")
        self.window, self.patience = window, patience

    def observe(self, step: StepView) -> str | None:
        raise NotImplementedError("HINT: which StepView fields differ on every call even when nothing changed?")
