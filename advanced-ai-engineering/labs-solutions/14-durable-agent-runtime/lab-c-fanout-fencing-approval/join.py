"""Reference: the join view is a pure fold of the journal."""
from __future__ import annotations

from dataclasses import dataclass, field

from sim import History


@dataclass(frozen=True)
class Policy:
    kind: str
    k: int = 0


@dataclass
class JoinView:
    status: str = "open"
    decided_at: float | None = None
    counted: list[str] = field(default_factory=list)
    late: list[str] = field(default_factory=list)


class Coordinator:
    def __init__(self, journal: History, policy: Policy):
        self.journal, self.policy = journal, policy

    def _members(self):
        for e in self.journal.events:
            if e["type"] == "Membership":
                return e["children"], e["deadline"]
        return [], None

    def start(self, children: list[str], deadline: float) -> None:
        if not self._members()[0]:
            self.journal.append("Membership", children=children, deadline=deadline)

    def view(self) -> JoinView:
        """Decisions follow from the message events, so none is stored separately."""
        children, deadline = self._members()
        out, gave_up = JoinView(), set()
        need = {"any": 1, "all": len(children)}.get(self.policy.kind, self.policy.k)

        def close(status, at):
            out.status, out.decided_at = status, at

        def expire():
            met = self.policy.kind == "partial" and len(out.counted) >= need
            close("satisfied" if met else "not_satisfied", deadline)

        for e in self.journal.events:
            if e["type"] not in ("Child", "Tick", "Cancel"):
                continue
            if out.status == "open" and (e["at"] > deadline or (e["type"] == "Tick" and e["at"] >= deadline)):
                expire()
            if e["type"] == "Cancel" and out.status == "open":
                close("cancelled", e["at"])
            if e["type"] != "Child":
                continue
            child = e["child"]
            if e["kind"] == "completed":
                if out.status != "open":
                    out.late.append(child)
                elif child not in out.counted:
                    out.counted.append(child)
            elif e["kind"] == "gave_up":
                gave_up.add(child)
            if out.status != "open":
                continue
            everyone = len(out.counted) == len(children)
            if self.policy.kind == "partial":
                if everyone:
                    close("satisfied", e["at"])
                elif len(children) - len(gave_up) < need:
                    close("not_satisfied", e["at"])
            elif len(out.counted) >= need:
                close("satisfied", e["at"])
            elif len(children) - len(gave_up) < need:
                close("not_satisfied", e["at"])
        return out

    def deliver(self, child: str, attempt: int, kind: str, at: float) -> str:
        if child not in self._members()[0]:
            return "unknown"
        for e in self.journal.events:
            if e["type"] == "Child" and e["child"] == child and e["kind"] == kind and (
                    kind == "completed" or e["attempt"] == attempt):
                return "duplicate"
        self.journal.append("Child", child=child, attempt=attempt, kind=kind, at=at)
        if kind != "completed":
            return "recorded"
        return "late" if child in self.view().late else "counted"

    def tick(self, now: float) -> None:
        if self.view().status == "open" and now >= self._members()[1]:
            self.journal.append("Tick", at=now)

    def cancel(self, now: float) -> None:
        if self.view().status == "open":
            self.journal.append("Cancel", at=now)


def attempted_work(attempts: list[tuple], decided_at: float, cancel_immediate: bool = True) -> float:
    if not cancel_immediate:
        return sum(end - start for _, start, end in attempts)
    return sum(max(0, min(end, decided_at) - start) for _, start, end in attempts)
