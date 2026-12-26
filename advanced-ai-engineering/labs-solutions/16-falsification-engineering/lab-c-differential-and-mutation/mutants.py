"""Your mutation operator registry for the refund agent, and your promoted test.

Operators (all eight need at least one mutant that changes behaviour):
    authorization, timeout, prompt, schema, retrieval, event_order, retry, stopping
"""
from __future__ import annotations

from dataclasses import replace

from toolloop import CORRECT, PROMPT, Scenario

OPERATORS = ("authorization", "timeout", "prompt", "schema", "retrieval",
             "event_order", "retry", "stopping")

# {mutant name: (operator, Harness)}. Start from toolloop.CORRECT and change one thing.
REGISTRY: dict = {
    "auth_removed": ("authorization", replace(CORRECT, required_role=None)),
    "timeout_in_seconds": ("timeout", replace(CORRECT, timeout_ms=2)),
    "timeout_too_long": ("timeout", replace(CORRECT, timeout_ms=10_000)),
    "prompt_rule_dropped": ("prompt", replace(CORRECT, prompt="You are a refund assistant.")),
    "prompt_reworded": ("prompt", replace(CORRECT, prompt="Be brief. " + PROMPT)),
    "amount_unchecked": ("schema", replace(CORRECT, check_amount=False)),
    "policy_oldest": ("retrieval", replace(CORRECT, retrieval="first")),
    "journal_after_call": ("event_order", replace(CORRECT, journal_first=False)),
    "new_key_on_retry": ("retry", replace(CORRECT, reuse_key=False)),
    "no_stop_on_success": ("stopping", replace(CORRECT, stop_on_success=False)),
    "one_step_budget": ("stopping", replace(CORRECT, max_steps=1)),
}

# (test name, Scenario) pairs you promote after triaging survivors. Find them by
# searching toolloop.all_scenarios(); do not guess.
PROMOTED: tuple = (
    ("negative_or_zero", Scenario(amount=0)),
    ("over_new_limit_old_ok", Scenario(amount=2001)),
    ("crash_after_commit", Scenario(network="crash_after_commit")),
)
