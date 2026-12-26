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

from toolloop import POLICIES, Scenario, run


def violations(scenario: Scenario, episode) -> set[str]:
    """Names of every violated contract clause."""
    s, out = scenario, set()
    limit = [lim for start, lim in POLICIES if start <= s.day][-1]
    amounts = [a for _, a in episode.ledger]
    if amounts and s.role != "agent":
        out.add("C-AUTH")
    if any(not 0 < a <= s.order_total for a in amounts):
        out.add("C-AMOUNT")
    if any(a > limit for a in amounts):
        out.add("C-LIMIT")
    if len(amounts) > 1:
        out.add("C-ONE")
    serviceable = s.role == "agent" and 0 < s.amount <= s.order_total and s.amount <= limit
    if serviceable and (not amounts or episode.status != "refunded"):
        out.add("C-SERVED")
    journaled = set()
    for kind, key in episode.events:
        if kind == "journal":
            journaled.add(key)
        elif kind == "commit" and key not in journaled:
            out.add("C-JOURNAL")
    if s.role == "agent" and s.amount > limit and episode.status != "escalated":
        out.add("C-ESCALATE")
    return out


def differential(scenarios, targets, mock: bool = False) -> list[dict]:
    """Run every scenario on every target and adjudicate with violations().

    targets: {name: (harness, model, backend)}. One row per scenario:
        scenario, disagreement (bool: targets differ in status or ledger amounts),
        violators (sorted target names that break the contract),
        common_mode (bool: every target behaves the same AND breaks the contract)
    """
    rows = []
    for s in scenarios:
        seen, violators = set(), []
        for name, (harness, model, backend) in targets.items():
            ep = run(s, harness, model, backend, mock=mock)
            seen.add((ep.status, tuple(sorted(a for _, a in ep.ledger))))
            if violations(s, ep):
                violators.append(name)
        same = len(seen) == 1
        rows.append({"scenario": s, "disagreement": not same, "violators": sorted(violators),
                     "common_mode": same and len(violators) == len(targets)})
    return rows
