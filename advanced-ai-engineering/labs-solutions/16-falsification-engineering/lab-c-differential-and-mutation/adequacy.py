"""Mutation adequacy: kill matrix, triage and score. You write this.

A test is a callable test(mutant) -> True (pass) or False. A mutant is whatever
the tests accept. An exception from a test on a mutant means the mutant cannot
run (invalid).
"""
from __future__ import annotations


def kill_matrix(mutants: dict, tests: dict) -> dict:
    """{mutant name: {"killers": sorted test names that returned False, "invalid": bool}}"""
    matrix = {}
    for name, mutant in mutants.items():
        try:
            killers = sorted(t for t, test in tests.items() if not test(mutant))
            matrix[name] = {"killers": killers, "invalid": False}
        except Exception:
            matrix[name] = {"killers": [], "invalid": True}
    return matrix


def mutation_score(killed: int, generated: int, equivalent: int = 0, invalid: int = 0) -> float:
    """MS = K / (M - E). ValueError if no mutant is killable or K exceeds M - E."""
    killable = generated - equivalent - invalid
    if killable <= 0 or not 0 <= killed <= killable:
        raise ValueError("inconsistent counts")
    return killed / killable


def triage(matrix: dict, equivalent: set) -> dict:
    """Classify a kill matrix.

    equivalent: mutant names you adjudicated as behaviour-preserving.
    Returns {"killed": [...], "survived": [...], "equivalent": [...],
    "invalid": [...], "subsumed": [...], "score": float}, names sorted.
    "subsumed": a killed mutant that every killer of some OTHER killed mutant also
    kills. Of two mutants with identical killer sets, keep the first by name.
    ValueError if a mutant declared equivalent was killed.
    """
    invalid = sorted(n for n, r in matrix.items() if r["invalid"])
    killed = sorted(n for n, r in matrix.items() if r["killers"])
    if set(killed) & set(equivalent):
        raise ValueError("a killed mutant is not equivalent")
    survived = sorted(n for n, r in matrix.items() if not r["killers"] and n not in equivalent and n not in invalid)
    sets = {n: set(matrix[n]["killers"]) for n in killed}
    subsumed = [a for a in killed
                if any(b != a and sets[b] <= sets[a] and (sets[b] < sets[a] or b < a) for b in killed)]
    return {"killed": killed, "survived": survived, "equivalent": sorted(equivalent), "invalid": invalid,
            "subsumed": subsumed,
            "score": mutation_score(len(killed), len(matrix), len(equivalent), len(invalid))}


def behaviourally_equal(a, b, scenarios, execute) -> bool:
    """True when execute(x, a) == execute(x, b) for every scenario x. This is
    evidence of equivalence on these scenarios only."""
    return all(execute(x, a) == execute(x, b) for x in scenarios)
