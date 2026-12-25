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
    a = alpha if isinstance(alpha, Fraction) else Fraction(str(alpha))
    if n < 1 or not 0 < a < 1:
        raise ValueError("need n >= 1 and 0 < alpha < 1")
    return math.ceil((n + 1) * (1 - a))


def nonconformity(claims: Claims) -> float:
    """r = score of the most-trusted FALSE claim, or -inf when no claim is false."""
    return max((s for s, ok in claims if not ok), default=-math.inf)


def conformal_threshold(r: list[float], alpha) -> float:
    """q_hat: the k-th smallest r, ties counted with multiplicity; +inf when k > n."""
    k = conformal_rank(len(r), alpha)
    return math.inf if k > len(r) else sorted(r)[k - 1]


def filter_claims(claims: Claims, q_hat: float) -> Claims:
    """Claims to deliver, in order. An empty list means abstain."""
    return [c for c in claims if c[0] > q_hat]


def gate_nonconformity(claims: Claims) -> float:
    """Score for the all-or-nothing abstention gate, for the same covered event.

    The gate delivers the WHOLE output when its least-trusted claim scores above
    the threshold, and abstains otherwise. Return the value r such that "the gate
    delivers an output with a false claim" happens exactly when threshold < r.
    Use -inf when the output has no false claim. Every output has >= 1 claim.
    """
    return min(s for s, _ in claims) if any(not ok for _, ok in claims) else -math.inf


def binomial_ci(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided interval for a proportion.

    The lower end is 0 when hits == 0, the upper end is 1 when hits == n.
    """
    from scipy.stats import beta
    tail = (1 - level) / 2
    lo = 0.0 if hits == 0 else float(beta.ppf(tail, hits, n - hits + 1))
    hi = 1.0 if hits == n else float(beta.ppf(1 - tail, hits + 1, n - hits))
    return lo, hi


def meets_target(hits: int, trials: int, alpha, delta: float = 1e-4) -> bool:
    """Is a simulation consistent with coverage >= 1 - alpha?

    Each trial draws its own calibration set and its own test output, so hits is
    Binomial(trials, p). Return False only when a count this LOW has probability
    below delta if p were exactly 1 - alpha. So a correct filter fails this check
    with probability at most delta, and more trials make the check stricter.
    """
    from scipy.stats import binom
    return bool(binom.cdf(hits, trials, 1 - float(alpha)) >= delta)


def coverage_report(outputs: list[Claims], q_hat: float, level: float = 0.95) -> dict:
    """Apply a frozen threshold to labeled held-out outputs.

    Return "n"; "hits" (outputs whose kept claims are all true, abstentions
    included); "coverage" (hits / n); "ci" (binomial_ci); "abstention_rate"; and
    "retained_fraction" (kept claims / all claims, pooled over outputs).
    """
    kept = [filter_claims(o, q_hat) for o in outputs]
    hits = sum(all(ok for _, ok in k) for k in kept)
    return {"n": len(outputs), "hits": hits, "coverage": hits / len(outputs),
            "ci": binomial_ci(hits, len(outputs), level),
            "abstention_rate": sum(not k for k in kept) / len(outputs),
            "retained_fraction": sum(map(len, kept)) / sum(map(len, outputs))}
