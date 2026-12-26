"""Mutation adequacy: kill matrix, triage and score. You write this.

A test is a callable test(mutant) -> True (pass) or False. A mutant is whatever
the tests accept. An exception from a test on a mutant means the mutant cannot
run (invalid).
"""
from __future__ import annotations


def kill_matrix(mutants: dict, tests: dict) -> dict:
    """{mutant name: {"killers": sorted test names that returned False, "invalid": bool}}"""
    raise NotImplementedError("HINT: an exception is not a kill")


def mutation_score(killed: int, generated: int, equivalent: int = 0, invalid: int = 0) -> float:
    """MS = K / (M - E). ValueError if no mutant is killable or K exceeds M - E."""
    raise NotImplementedError("HINT: Lesson 16.4")


def triage(matrix: dict, equivalent: set) -> dict:
    """Classify a kill matrix.

    equivalent: mutant names you adjudicated as behaviour-preserving.
    Returns {"killed": [...], "survived": [...], "equivalent": [...],
    "invalid": [...], "subsumed": [...], "score": float}, names sorted.
    "subsumed": a killed mutant that every killer of some OTHER killed mutant also
    kills. Of two mutants with identical killer sets, keep the first by name.
    ValueError if a mutant declared equivalent was killed.
    """
    raise NotImplementedError("HINT: subsumption is a subset relation between killer sets")


def behaviourally_equal(a, b, scenarios, execute) -> bool:
    """True when execute(x, a) == execute(x, b) for every scenario x. This is
    evidence of equivalence on these scenarios only."""
    raise NotImplementedError("HINT: compare everything observable, not only the status")
