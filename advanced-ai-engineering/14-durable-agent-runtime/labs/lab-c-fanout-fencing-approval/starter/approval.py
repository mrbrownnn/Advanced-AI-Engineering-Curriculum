"""Durable, authenticated human approval. Lesson 14.4."""
from __future__ import annotations

from dataclasses import dataclass

from parties import MAY_APPROVE, SECRETS, Executor, signature
from sim import History, SimClock


@dataclass(frozen=True)
class Decision:
    decision_id: str
    approval_id: str
    preview: str
    verdict: str          # "approve" or "reject"
    approver: str
    signature: str


class ApprovalGate:
    """All state lives in `journal`; a restart builds a new gate over it."""

    def __init__(self, journal: History, clock: SimClock, executor: Executor):
        self.journal, self.clock, self.executor = journal, clock, executor

    def request(self, approval_id: str, preview: str, action: str, expires_at: float) -> None:
        """Persist a request. Same id with a new preview supersedes the old one.
        Repeating an identical call changes nothing."""
        raise NotImplementedError("HINT: bind approval to the exact preview")

    def cancel(self) -> None:
        """The workflow is cancelled: nothing may be approved or executed afterwards."""
        raise NotImplementedError("HINT: persist it")

    def decide(self, decision: Decision) -> str:
        """Journal the decision with its result (the audit trail) and return the
        result: the first that applies of
          "unauthenticated"  signature does not match (parties.signature, constant-time compare)
          "unauthorized"     approver is not in MAY_APPROVE
          "unknown_request"
          "duplicate"        this decision_id was already accepted
          "cancelled"
          "expired"          clock.now() >= expires_at
          "wrong_version"    preview differs from the current request
          "already_decided"  another decision was accepted for this request and preview
          "accepted"
        """
        raise NotImplementedError("HINT: authenticate before you trust any field")

    def run_pending(self) -> list[str]:
        """Execute, once each, the actions of accepted "approve" decisions that are not
        cancelled or superseded; return the approval_ids executed now. The executor key
        is the approval_id and preview. Safe after a crash at any boundary."""
        raise NotImplementedError("HINT: record completion after the effect; dedup covers the gap")
