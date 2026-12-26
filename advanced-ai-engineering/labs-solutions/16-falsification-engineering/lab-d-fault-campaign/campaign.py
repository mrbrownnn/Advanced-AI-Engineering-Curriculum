"""Search policies, containment, ledger and estimates for the fault campaign. You write this.

A cluster is (invariant, boundary) from Lab A's oracle. One case can show several.
"""
from __future__ import annotations

import numpy as np

from campaign_space import (RISK_CANCEL_P, RISK_WEIGHTS, SEVERITY, TARGET, WORKLOAD_CANCEL_P,
                            WORKLOAD_RATES, cost, random_case)
from oracle import violations
from payments import run
from sandbox import Sandbox
from stats import clopper_pearson

LEDGER_FIELDS = ("original_case", "minimized_case", "shrink_log", "signature", "oracle",
                 "adjudication", "replay", "root_cause", "promotion", "open_gap",
                 "retire_refresh", "owner", "severity", "versions")


class ContainmentError(Exception):
    """Cleanup did not restore the sandbox. The campaign is invalid."""


def cells(trace, outcome) -> set:
    """Coverage cells of one executed case:
    ("attempt", n, fault) for each attempt actually sent, ("pair", fault1, fault2)
    for each transfer as written, ("cancel", fault1) for each transfer with a
    cancel, ("transfers", count).
    """
    transfers = [s for s in trace if s.kind == "transfer"]
    found = {("attempt", e[2], e[3]) for e in outcome.events if e[0] == "send"}
    found |= {("pair", *s.faults) for s in transfers}
    found |= {("cancel", s.faults[0]) for s in transfers if s.cancel_after}
    found.add(("transfers", len(transfers)))
    return found


def pick_coverage(rng, covered: set, pool: int = 20):
    """Coverage-maximising baseline: draw `pool` uniform cases and return the one
    whose execution on TARGET adds the most cells not in `covered` (first on ties).
    """
    candidates = [random_case(rng) for _ in range(pool)]
    return max(candidates, key=lambda t: len(cells(t, run(t, TARGET)) - covered))


def pick_risk(rng):
    """Risk-weighted policy: one case drawn with RISK_WEIGHTS and RISK_CANCEL_P."""
    return random_case(rng, RISK_WEIGHTS, RISK_CANCEL_P)


def run_contained(sandbox, trace, config=TARGET, max_effects: int = 8) -> dict:
    """Run one fault case with a blast-radius limit, cleanup and a postcondition.

    Worst case effects = transfers x (config.max_attempts + 1). If that exceeds
    max_effects, do not execute: return {"status": "aborted", "violations": []}.
    Otherwise execute, judge with oracle.violations, ALWAYS clean up (also when
    something raises), then raise ContainmentError if the sandbox ledger is not
    empty. Return {"status": "ran", "violations": [...], "outcome": outcome}.
    """
    transfers = sum(s.kind == "transfer" for s in trace)
    if transfers * (config.max_attempts + 1) > max_effects:
        return {"status": "aborted", "violations": []}
    try:
        outcome = sandbox.execute(trace, config)
        found = violations(outcome)
    finally:
        sandbox.cleanup()
        if sandbox.ledger:
            raise ContainmentError(f"{len(sandbox.ledger)} effects left after cleanup")
    return {"status": "ran", "violations": found, "outcome": outcome}


def run_campaign(policy: str, budget: float, seed: int) -> dict:
    """policy is "coverage" or "risk". Use numpy default_rng(seed) only.

    Run cases in a fresh Sandbox with max_effects=9 (the largest declared case) until the next case would push the total cost
    over `budget` (then stop; do not run it). Returns:
        cases     list of {"trace", "cost", "status", "clusters"}
        cost      total cost spent, <= budget
        clusters  {(invariant, boundary): first trace that showed it}
    """
    if policy not in ("coverage", "risk"):
        raise ValueError(policy)
    rng = np.random.default_rng(seed)
    sandbox, covered, cases, clusters, spent = Sandbox(), set(), [], {}, 0.0
    while True:
        trace = pick_coverage(rng, covered) if policy == "coverage" else pick_risk(rng)
        price = cost(trace)
        if spent + price > budget:
            return {"cases": cases, "cost": spent, "clusters": clusters}
        spent += price
        record = run_contained(sandbox, trace, max_effects=9)
        found = sorted({(v.invariant, v.boundary) for v in record["violations"]})
        if record["status"] == "ran":
            covered |= cells(trace, record["outcome"])
        for cluster in found:
            clusters.setdefault(cluster, trace)
        cases.append({"trace": trace, "cost": price, "status": record["status"], "clusters": found})


def weighted_yield(found, weights, total_cost: float) -> float:
    """Y = sum of weights[c] over UNIQUE clusters c in `found`, divided by cost."""
    return sum(weights[c] for c in set(found)) / total_cost


def severity_weights(clusters) -> dict:
    """{cluster: SEVERITY[invariant]} for the given clusters."""
    return {c: SEVERITY[c[0]] for c in clusters}


def workload_estimate(n: int, seed: int) -> dict:
    """Failure probability of a case of normal traffic on TARGET.

    Draw n independent cases with WORKLOAD_RATES and WORKLOAD_CANCEL_P; a case
    fails if it has any violation. Returns {"k", "n", "interval"} (exact 95%).
    Never reuse cases found by search.
    """
    rng = np.random.default_rng([seed, 2])
    k = sum(bool(violations(run(random_case(rng, WORKLOAD_RATES, WORKLOAD_CANCEL_P), TARGET)))
            for _ in range(n))
    return {"k": k, "n": n, "interval": clopper_pearson(k, n)}


def ledger_entry(**fields) -> dict:
    """Return the entry if it has every LEDGER_FIELDS key with a non-empty value;
    otherwise raise ValueError naming the missing ones."""
    missing = [f for f in LEDGER_FIELDS if not fields.get(f)]
    if missing:
        raise ValueError(f"missing ledger fields: {', '.join(missing)}")
    return fields
