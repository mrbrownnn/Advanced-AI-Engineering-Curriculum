"""Contract-first dispatch (Lessons 12.2 and 12.5). Fill the bodies."""
from __future__ import annotations

from contracts import Approval, Grant, ToolContract, authorize, intent_hash, validate_args  # noqa: F401
from envelope import (Effect, EffectClass, Envelope, ErrorClass, apply_read_back, may_claim_success,  # noqa: F401
                      may_retry, observe)
from toolserver import ConnectError, ResponseTimeout  # noqa: F401


class Gateway:
    def __init__(self, server, clock, catalog: dict[str, ToolContract], grants: dict[tuple[str, str], Grant]):
        self.server, self.clock, self.catalog, self.grants = server, clock, catalog, grants
        self.log: list[Envelope] = []   # every envelope, rejections included, in order

    def call(self, tool: str, args: dict, caller: str, call_id: str, approval: Approval | None = None) -> Envelope:
        """At most one physical attempt. Append the envelope to self.log and return it.

        Dispatch only if D = V_schema and V_policy and V_pre, checked in that order; the
        first failure gives SCHEMA, POLICY or PRECONDITION with authorized=False,
        dispatched=False, effect ABSENT for a write and NONE for a read. An unknown
        tool is SCHEMA with version "" and effect NONE.
        """
        raise NotImplementedError("HINT: build the base envelope first; every path returns one")

    def settle(self, env: Envelope, *, poll_s: float = 1.0, max_wait_s: float = 90.0) -> Envelope:
        """Read back a write until its effect is APPLIED, ABSENT or MISMATCH, or until
        max_wait_s has passed since this method was called. Wait poll_s on the clock
        between reads. A read-back that raises ConnectError is not evidence: keep trying.
        Return env unchanged if it was not dispatched, is read-only, or is already
        ABSENT. Append the final envelope to self.log if it changed.
        """
        raise NotImplementedError("HINT: reuse the same call_id; do not send the write again")

    def execute(self, tool: str, args: dict, caller: str, call_id: str, approval: Approval | None = None,
                max_attempts: int = 3, max_wait_s: float = 90.0) -> tuple[str, Envelope]:
        """call, settle, and retry while may_retry allows it and attempts remain.

        Before a retry wait retry_after_s if the server gave one, else 0.5 s. A retry
        uses the same call_id and passes every check again.
        Return (status, last envelope) with status:
            "success"    may_claim_success holds
            "rejected"   nothing was dispatched by the last call because a check failed
            "escalated"  a write whose effect is UNKNOWN, REPORTED or MISMATCH
            "failed"     everything else
        """
        raise NotImplementedError("HINT: decide from the envelope only, never from the response text")
