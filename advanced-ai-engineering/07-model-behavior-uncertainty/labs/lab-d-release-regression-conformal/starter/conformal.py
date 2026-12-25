"""Conformal claim filter (Lesson 7.5, this module's construction).

An output is a list of (score, is_true) claims. The covered event for one output
is "every kept claim is labeled true". Dropping everything (abstaining) satisfies it.
"""
from __future__ import annotations

import math
from fractions import Fraction

Claims = list[tuple[float, bool]]


def conformal_rank(n: int, alpha) -> int:
    """k = ceil((n + 1) * (1 - alpha)) in exact arithmetic. k may be n + 1.

    alpha: str ("0.7"), Fraction, or float. A float means the decimal it prints as,
    so 0.7 is exactly 7/10. Raise ValueError unless n >= 1 and 0 < alpha < 1.
    """
    raise NotImplementedError("HINT: In floating point, 10 * (1 - 0.7) is a hair above 3. Convert alpha to a Fraction through its printed form.")


def nonconformity(claims: Claims) -> float:
    """r = score of the most-trusted FALSE claim, or -inf when no claim is false."""
    raise NotImplementedError("HINT: Which single claim decides how high the threshold must go to make this output clean?")


def conformal_threshold(r: list[float], alpha) -> float:
    """q_hat: the k-th smallest r, ties counted with multiplicity; +inf when k > n."""
    raise NotImplementedError("HINT: Sort all n scores and take position k, counting from 1. What if k is n + 1?")


def filter_claims(claims: Claims, q_hat: float) -> Claims:
    """Claims to deliver, in order. An empty list means abstain."""
    raise NotImplementedError("HINT: Decide what happens to a claim whose score equals q_hat. Lesson 7.5 step 6 has the reason.")


def gate_nonconformity(claims: Claims) -> float:
    """Score for the all-or-nothing abstention gate, for the same covered event.

    The gate delivers the WHOLE output when its least-trusted claim scores above
    the threshold, and abstains otherwise. Return the value r such that "the gate
    delivers an output with a false claim" happens exactly when threshold < r.
    Use -inf when the output has no false claim. Every output has >= 1 claim.
    """
    raise NotImplementedError("HINT: The gate looks at the minimum score. When is delivering this output an error?")


def binomial_ci(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided interval for a proportion.

    The lower end is 0 when hits == 0, the upper end is 1 when hits == n.
    """
    raise NotImplementedError("HINT: scipy.stats.beta.ppf gives both ends. The two shape parameters differ by one between the ends.")


def meets_target(hits: int, trials: int, alpha, delta: float = 1e-4) -> bool:
    """Is a simulation consistent with coverage >= 1 - alpha?

    Each trial draws its own calibration set and its own test output, so hits is
    Binomial(trials, p). Return False only when a count this LOW has probability
    below delta if p were exactly 1 - alpha. So a correct filter fails this check
    with probability at most delta, and more trials make the check stricter.
    """
    raise NotImplementedError("HINT: This is a one-sided exact binomial test. scipy.stats.binom.cdf is all you need.")


def coverage_report(outputs: list[Claims], q_hat: float, level: float = 0.95) -> dict:
    """Apply a frozen threshold to labeled held-out outputs.

    Return "n"; "hits" (outputs whose kept claims are all true, abstentions
    included); "coverage" (hits / n); "ci" (binomial_ci); "abstention_rate"; and
    "retained_fraction" (kept claims / all claims, pooled over outputs).
    """
    raise NotImplementedError("HINT: An abstention is a hit, which is why coverage must never be reported without the other two rates.")
