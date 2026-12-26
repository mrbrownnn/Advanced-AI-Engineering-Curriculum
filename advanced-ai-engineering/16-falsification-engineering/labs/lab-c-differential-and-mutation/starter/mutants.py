"""Your mutation operator registry for the refund agent, and your promoted test.

Operators (all eight need at least one mutant that changes behaviour):
    authorization, timeout, prompt, schema, retrieval, event_order, retry, stopping
"""
from __future__ import annotations

OPERATORS = ("authorization", "timeout", "prompt", "schema", "retrieval",
             "event_order", "retry", "stopping")

# {mutant name: (operator, Harness)}. Start from toolloop.CORRECT and change one thing.
REGISTRY: dict = {}

# (test name, Scenario) pairs you promote after triaging survivors. Find them by
# searching toolloop.all_scenarios(); do not guess.
PROMOTED: tuple = ()
