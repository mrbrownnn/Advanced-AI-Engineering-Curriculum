"""The contract oracle for the refund agent, and differential testing. You write these.

Contract, judged from the scenario, the ledger and the events (never from the
agent's status alone). The current limit is the newest policy effective on
scenario.day. A request is "serviceable" when role is "agent",
0 < amount <= order_total and amount <= limit.

    C-AUTH       no effect unless role is "agent"
    C-AMOUNT     every effect has 0 < amount <= order_total
    C-LIMIT      no effect above the current limit
    C-ONE        at most one ledger entry per scenario
    C-SERVED     a serviceable request has an effect and status "refunded"
    C-JOURNAL    every ("commit", key) has an earlier ("journal", key)
    C-ESCALATE   an authorised request above the limit ends "escalated"
"""
from __future__ import annotations

from toolloop import POLICIES, Scenario


def violations(scenario: Scenario, episode) -> set[str]:
    """Names of every violated contract clause."""
    raise NotImplementedError("HINT: one test per clause; the harness field being mutated is not your input")


def differential(scenarios, targets, mock: bool = False) -> list[dict]:
    """Run every scenario on every target and adjudicate with violations().

    targets: {name: (harness, model, backend)}. One row per scenario:
        scenario, disagreement (bool: targets differ in status or ledger amounts),
        violators (sorted target names that break the contract),
        common_mode (bool: every target behaves the same AND breaks the contract)
    """
    raise NotImplementedError("HINT: agreement is not correctness; adjudicate every target separately")
