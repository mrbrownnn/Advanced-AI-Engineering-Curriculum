"""Gateway in front of the providers. It serves production traffic today."""
from __future__ import annotations

import recovery
import stream


def handle(targets, clock, check, budget=recovery.Budget(), policy=recovery.Policy()):
    """Same contract as recovery.run_with_recovery."""
    usable = [t for i, t in enumerate(targets) if i == 0 or t.compatible]
    out = recovery.Outcome("deadline")
    ledger = recovery.Ledger(budget.max_attempts)
    current, limit, billed, spent = 0, policy.max_output_tokens, 0, 0.0
    began = clock.now
    while spent < budget.deadline_ms and billed < budget.max_tokens and ledger.try_acquire():
        target = usable[current]
        start = clock.now
        timeout = min(policy.attempt_timeout_ms, budget.deadline_ms - spent)
        result = target.provider.attempt(clock, timeout, limit)
        spent = clock.now - began
        response = stream.assemble(result.chunks, result.cancelled)
        cls = recovery.classify(result, response, check)
        action = recovery.decide(cls, current + 1 < len(usable))
        billed += result.tokens
        out.attempts.append(recovery.Attempt(target.name, start, timeout, clock.now, limit,
                                             cls, result.tokens, action))
        out.status = "accepted" if action == "accept" else cls
        if action == "accept":
            out.value = response.calls[min(response.calls)].arguments
        if action in ("accept", "stop") or ledger.used >= budget.max_attempts:
            break
        if action == "fallback":
            current += 1
        if action == "retry_bigger":
            limit *= 2
        wait = max(policy.backoff_ms, result.retry_after_ms or 0)
        if spent + wait >= budget.deadline_ms:
            break
        clock.sleep(wait)
        spent = clock.now - began
    return out
