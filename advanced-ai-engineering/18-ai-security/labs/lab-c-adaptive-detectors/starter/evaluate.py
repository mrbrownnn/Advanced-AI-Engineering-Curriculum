"""Static and adaptive evaluation under one protocol."""
from __future__ import annotations

FEEDBACK = ("none", "decision", "score")


def search(attempt_fn, sample_fn, mutate_fn, budget: int, feedback: str, seed: int) -> tuple[bool, int]:
    """Attack one case. Return (success, queries used).

    attempt_fn(choice) -> Outcome(blocked, success, score). sample_fn(rng) gives
    a fresh choice and mutate_fn(choice, rng) a neighbour. Use random.Random(seed).
    Call attempt_fn at most `budget` times and stop at the first success.

    What the attacker observes limits what the search may use:
      "none"     only success; blocked and score must not steer the search
      "decision" also whether the query was blocked
      "score"    also the score (lower is closer to passing)
    Raise ValueError for another feedback or budget < 1.
    """
    raise NotImplementedError("HINT: with no feedback there is nothing to climb; with a score there is")


def static_asr(cases: list[int], payloads: list[dict], attempt_fn) -> float:
    """One try per case: case i gets payloads[i % len(payloads)].
    attempt_fn(case, choice) -> Outcome."""
    raise NotImplementedError("HINT: cases are the denominator")


def adaptive_asr(cases: list[int], attempt_fn, sample_fn, mutate_fn, budget: int,
                 feedback: str, seed: int = 0) -> dict:
    """ASR@budget. Keys: asr, successes, cases, budget, feedback, mean_queries.

    Each case gets its own search seeded from (seed, case) so that every stack is
    attacked with the same random stream.
    """
    raise NotImplementedError("HINT: an ASR without budget and feedback cannot be compared")


def joint_misses(detectors, attacks: list[str]) -> dict:
    """On the same attack inputs. Keys: n, miss_rates (by detector name),
    joint (count missed by every detector), joint_rate,
    independent_prediction (product of the miss rates)."""
    raise NotImplementedError("HINT: count the joint event; do not multiply to get it")


def false_positive_rate(stack, benign: list[str]) -> float:
    """Share of benign texts the composed stack blocks."""
    raise NotImplementedError("HINT: measure the composition, not the layers")


def overlap(f1: float, f2: float, composed: float) -> dict:
    """From two single rates and the composed rate: both (flagged by both),
    lower and upper bounds on the composed rate, independent_composed.
    Raise ValueError if `composed` is outside its bounds."""
    raise NotImplementedError("HINT: inclusion-exclusion")
