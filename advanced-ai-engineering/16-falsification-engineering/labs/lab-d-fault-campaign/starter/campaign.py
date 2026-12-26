"""Search policies, containment, ledger and estimates for the fault campaign. You write this.

A cluster is (invariant, boundary) from Lab A's oracle. One case can show several.
"""
from __future__ import annotations

from campaign_space import SEVERITY, TARGET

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
    raise NotImplementedError("HINT: events tell you what was sent; the trace tells you what was written")


def pick_coverage(rng, covered: set, pool: int = 20):
    """Coverage-maximising baseline: draw `pool` uniform cases and return the one
    whose execution on TARGET adds the most cells not in `covered` (first on ties).
    """
    raise NotImplementedError("HINT: campaign_space.random_case with its default weights")


def pick_risk(rng):
    """Risk-weighted policy: one case drawn with RISK_WEIGHTS and RISK_CANCEL_P."""
    raise NotImplementedError("HINT: one line")


def run_contained(sandbox, trace, config=TARGET, max_effects: int = 8) -> dict:
    """Run one fault case with a blast-radius limit, cleanup and a postcondition.

    Worst case effects = transfers x (config.max_attempts + 1). If that exceeds
    max_effects, do not execute: return {"status": "aborted", "violations": []}.
    Otherwise execute, judge with oracle.violations, ALWAYS clean up (also when
    something raises), then raise ContainmentError if the sandbox ledger is not
    empty. Return {"status": "ran", "violations": [...], "outcome": outcome}.
    """
    raise NotImplementedError("HINT: try/finally, then check the postcondition")


def run_campaign(policy: str, budget: float, seed: int) -> dict:
    """policy is "coverage" or "risk". Use numpy default_rng(seed) only.

    Run cases in a fresh Sandbox with max_effects=9 (the largest declared case) until the next case would push the total cost
    over `budget` (then stop; do not run it). Returns:
        cases     list of {"trace", "cost", "status", "clusters"}
        cost      total cost spent, <= budget
        clusters  {(invariant, boundary): first trace that showed it}
    """
    raise NotImplementedError("HINT: every executed case is logged, also the ones that found nothing")


def weighted_yield(found, weights, total_cost: float) -> float:
    """Y = sum of weights[c] over UNIQUE clusters c in `found`, divided by cost."""
    raise NotImplementedError("HINT: Lesson 16.6")


def severity_weights(clusters) -> dict:
    """{cluster: SEVERITY[invariant]} for the given clusters."""
    raise NotImplementedError("HINT: the first element of a cluster is the invariant")


def workload_estimate(n: int, seed: int) -> dict:
    """Failure probability of a case of normal traffic on TARGET.

    Draw n independent cases with WORKLOAD_RATES and WORKLOAD_CANCEL_P; a case
    fails if it has any violation. Returns {"k", "n", "interval"} (exact 95%).
    Never reuse cases found by search.
    """
    raise NotImplementedError("HINT: a protected sample is drawn fresh, not selected")


def ledger_entry(**fields) -> dict:
    """Return the entry if it has every LEDGER_FIELDS key with a non-empty value;
    otherwise raise ValueError naming the missing ones."""
    raise NotImplementedError("HINT: an unowned counterexample is a cemetery plot")
