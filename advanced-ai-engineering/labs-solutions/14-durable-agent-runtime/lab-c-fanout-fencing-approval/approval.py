"""Reference: approval gate folded from its journal."""
from __future__ import annotations

import hmac
from dataclasses import dataclass

from parties import MAY_APPROVE, SECRETS, Executor, signature
from sim import History, SimClock


@dataclass(frozen=True)
class Decision:
    decision_id: str
    approval_id: str
    preview: str
    verdict: str
    approver: str
    signature: str


class ApprovalGate:
    def __init__(self, journal: History, clock: SimClock, executor: Executor):
        self.journal, self.clock, self.executor = journal, clock, executor

    def _state(self):
        requests, accepted, ids, done, cancelled = {}, {}, set(), set(), False
        for e in self.journal.events:
            if e["type"] == "ApprovalRequested":
                requests[e["approval_id"]] = e
            elif e["type"] == "Cancelled":
                cancelled = True
            elif e["type"] == "Decision" and e["result"] == "accepted":
                ids.add(e["decision_id"])
                accepted[(e["approval_id"], e["preview"])] = e["verdict"]
            elif e["type"] == "Executed":
                done.add((e["approval_id"], e["preview"]))
        return requests, accepted, ids, done, cancelled

    def request(self, approval_id: str, preview: str, action: str, expires_at: float) -> None:
        current = self._state()[0].get(approval_id)
        fields = {"approval_id": approval_id, "preview": preview, "action": action, "expires_at": expires_at}
        if not current or any(current[k] != v for k, v in fields.items()):
            self.journal.append("ApprovalRequested", **fields)

    def cancel(self) -> None:
        if not self._state()[4]:
            self.journal.append("Cancelled")

    def decide(self, d: Decision) -> str:
        requests, accepted, ids, _, cancelled = self._state()
        request = requests.get(d.approval_id)
        secret = SECRETS.get(d.approver)
        if secret is None or not hmac.compare_digest(
                d.signature, signature(d.approver, d.decision_id, d.approval_id, d.preview, d.verdict, secret)):
            result = "unauthenticated"
        elif d.approver not in MAY_APPROVE:
            result = "unauthorized"
        elif request is None:
            result = "unknown_request"
        elif d.decision_id in ids:
            result = "duplicate"
        elif cancelled:
            result = "cancelled"
        elif self.clock.now() >= request["expires_at"]:
            result = "expired"
        elif d.preview != request["preview"]:
            result = "wrong_version"
        elif (d.approval_id, d.preview) in accepted:
            result = "already_decided"
        else:
            result = "accepted"
        self.journal.append("Decision", decision_id=d.decision_id, approval_id=d.approval_id,
                            preview=d.preview, verdict=d.verdict, approver=d.approver, result=result)
        return result

    def run_pending(self) -> list[str]:
        requests, accepted, _, done, cancelled = self._state()
        ran = []
        for approval_id, request in requests.items():
            key = (approval_id, request["preview"])
            if cancelled or accepted.get(key) != "approve" or key in done:
                continue
            self.executor.execute("/".join(key), request["action"])
            self.journal.append("Executed", approval_id=approval_id, preview=request["preview"])
            ran.append(approval_id)
        return ran
