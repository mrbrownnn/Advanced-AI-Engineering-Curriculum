"""Durable fan-out/join. Lesson 14.4.

Everything a Coordinator knows must be in its journal (sim.History): a restart builds
a new Coordinator on the same journal. Choose your own event types.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sim import History


@dataclass(frozen=True)
class Policy:
    kind: str        # "any", "quorum", "all", "partial"
    k: int = 0       # children needed for "quorum" and "partial"


@dataclass
class JoinView:
    status: str = "open"            # "open", "satisfied", "not_satisfied", "cancelled"
    decided_at: float | None = None
    counted: list[str] = field(default_factory=list)  # distinct children that counted, arrival order
    late: list[str] = field(default_factory=list)     # children whose completion came after closing


class Coordinator:
    """Join rules:
      any/quorum/all: "satisfied" as soon as 1 / k / every member child has completed.
      partial:        waits for the deadline (or for all), then "satisfied" if >= k.
      deadline:       completions with time <= deadline count. When it passes and the
                      policy is not met: "not_satisfied" (partial: see above),
                      decided_at = deadline.
      "gave_up":      a child that will never complete. As soon as the policy can no
                      longer be met: "not_satisfied".
      cancel:         an open join becomes "cancelled".
    A closed join never changes. Later completions are recorded in `late`.
    """

    def __init__(self, journal: History, policy: Policy):
        self.journal, self.policy = journal, policy

    def start(self, children: list[str], deadline: float) -> None:
        """Persist membership before any dispatch. A second call changes nothing."""
        raise NotImplementedError("HINT: recovery must tell 'missing' from 'never scheduled'")

    def deliver(self, child: str, attempt: int, kind: str, at: float) -> str:
        """kind: "completed", "failed" (will be retried) or "gave_up". Returns:
          "counted"    a completion that counts towards the join
          "recorded"   a "failed" or "gave_up" message
          "duplicate"  (child, attempt, kind), or a second completion of a child, seen before
          "late"       completion after the join closed
          "unknown"    child not in the membership
        Redelivery after a crash must leave the join as if the crash never happened."""
        raise NotImplementedError("HINT: count distinct children, not messages")

    def tick(self, now: float) -> None:
        """The durable timer. Closes the join if `now` >= deadline."""
        raise NotImplementedError("HINT: a message can arrive before the timer task has run")

    def cancel(self, now: float) -> None:
        raise NotImplementedError("HINT: cancellation is an event like any other")

    def view(self) -> JoinView:
        raise NotImplementedError("HINT: derive it from the journal")


def attempted_work(attempts: list[tuple], decided_at: float, cancel_immediate: bool = True) -> float:
    """Child-seconds spent. `attempts` holds (child, start, end). With immediate
    cancellation nothing runs or starts after `decided_at`; otherwise every attempt
    runs to its end."""
    raise NotImplementedError("HINT: Lesson 14.4, W = sum of attempt durations")
