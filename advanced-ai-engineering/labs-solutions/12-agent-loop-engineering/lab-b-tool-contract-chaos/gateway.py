"""Contract-first dispatch (Lessons 12.2 and 12.5)."""
from __future__ import annotations

from dataclasses import replace

from contracts import Approval, Grant, ToolContract, authorize, intent_hash, validate_args
from envelope import (Effect, EffectClass, Envelope, ErrorClass, apply_read_back, may_claim_success,
                      may_retry, observe)
from toolserver import ConnectError, ResponseTimeout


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
        contract = self.catalog.get(tool)
        now = self.clock.now()
        base = Envelope(call_id, tool, contract.version if contract else "", dict(args),
                        intent_hash(tool, contract.version if contract else "", args), caller,
                        authorized=False, dispatched=False, t_start_s=now, t_end_s=now)
        error = detail = None
        if contract is None:
            error, detail = ErrorClass.SCHEMA, "unknown tool"
        elif problems := validate_args(contract, args):
            error, detail = ErrorClass.SCHEMA, "; ".join(problems)
        elif why := authorize(contract, args, caller, self.grants, approval, now):
            error, detail = ErrorClass.POLICY, why
        elif contract.precondition and (why := contract.precondition(self.server, args)):
            error, detail = ErrorClass.PRECONDITION, why
        if error:
            writes = contract is not None and contract.effect_class is not EffectClass.READ_ONLY
            env = replace(base, error=error, detail=detail, effect=Effect.ABSENT if writes else Effect.NONE)
        else:
            try:
                outcome = self.server.send(tool, args, call_id, caller, contract.timeout_s)
            except (ConnectError, ResponseTimeout) as exc:
                outcome = exc
            env = observe(contract, replace(base, authorized=True), outcome, self.clock.now())
        self.log.append(env)
        return env

    def settle(self, env: Envelope, *, poll_s: float = 1.0, max_wait_s: float = 90.0) -> Envelope:
        """Read back a write until its effect is APPLIED, ABSENT or MISMATCH, or until
        max_wait_s has passed since this method was called. Wait poll_s on the clock
        between reads. A read-back that raises ConnectError is not evidence: keep trying.
        Return env unchanged if it was not dispatched, is read-only, or is already
        ABSENT. Append the final envelope to self.log if it changed.
        """
        done = {Effect.APPLIED, Effect.ABSENT, Effect.MISMATCH, Effect.NONE}
        if not env.dispatched or env.effect in done:
            return env
        contract, start, before = self.catalog[env.tool], self.clock.now(), env
        while True:
            try:
                env = apply_read_back(contract, env, self.server.read_back(env.call_id))
            except ConnectError:
                pass
            if env.effect in done or self.clock.now() + poll_s - start > max_wait_s:
                break
            self.clock.advance(poll_s)
        if env != before:
            self.log.append(env)
        return env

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
        for attempt in range(1, max_attempts + 1):
            env = self.settle(self.call(tool, args, caller, call_id, approval), max_wait_s=max_wait_s)
            contract = self.catalog.get(tool)
            if contract is None or not may_retry(contract, env) or attempt == max_attempts:
                break
            self.clock.advance(env.retry_after_s if env.retry_after_s is not None else 0.5)
        if contract is not None and may_claim_success(contract, env):
            return "success", env
        if not env.authorized:
            return "rejected", env
        if env.effect in (Effect.UNKNOWN, Effect.REPORTED, Effect.MISMATCH):
            return "escalated", env
        return "failed", env
