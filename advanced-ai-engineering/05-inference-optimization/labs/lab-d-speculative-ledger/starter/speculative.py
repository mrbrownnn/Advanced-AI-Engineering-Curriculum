"""The exact speculative sampling rule (Lesson 5.5). You write this file.

A distribution is a list of probabilities indexed by token. Entries may be float or
fractions.Fraction. Use only + - * / min max sum on them, so that Fractions stay
exact: no numpy, no rounding, no tolerance. p is the target, q is the draft.
"""
from __future__ import annotations


def accept_prob(p, q, token: int):
    """Probability of accepting `token` after it was drafted from q (so q[token] > 0)."""
    raise NotImplementedError("HINT: a probability cannot exceed 1.")


def residual(p, q) -> list:
    """Distribution of the emitted token after a rejection.

    If p == q a rejection cannot happen; return p so that callers need no special case.
    """
    raise NotImplementedError("HINT: how much target mass has the accept path not produced yet?")


def emitted_distribution(p, q, *, resample="residual", draft="sample") -> list:
    """Exact distribution of the token emitted at one position.

    resample  "residual" (the rule) or "target" (resample a rejection from p unchanged)
    draft     "sample" (token drawn from q) or "argmax" (always the most likely draft
              token, lowest index on a tie, while the accept ratio still uses the full q)
    The non-default settings are the Lesson 5.5 counterexamples.
    """
    raise NotImplementedError("HINT: a token arrives in two ways. Add both.")


def enumerate_joint(p1, p2, q1, q2, gamma: int, *, resample="residual") -> dict:
    """Exact joint distribution {(x1, x2): probability} of the first two emitted tokens.

    p1, q1 are distributions for position 1. p2[x1], q2[x1] are the distributions for
    position 2 after token x1. gamma is 1 or 2 drafts per cycle. Walk every path: each
    draft, accept or reject, and the token emitted by the target. When the first cycle
    commits only one token, a new cycle starts at position 2 on the token actually
    emitted. Do not sample. Do not write p1 * p2 anywhere: that is the claim being
    tested. Include all pairs, also those with probability 0.
    """
    raise NotImplementedError("HINT: list what can happen to draft 1, then to draft 2, on paper first.")


def verify(drafts, p_rows, q_rows, accept_u, emit_u: float) -> tuple[list[int], int]:
    """One sampled cycle after drafting. Return (committed tokens, accepted drafts n).

    drafts    gamma draft tokens
    p_rows    gamma + 1 target distributions, given the prefix plus 0..gamma drafts
    q_rows    gamma draft distributions
    accept_u  gamma uniforms in [0, 1); draft i is accepted when accept_u[i] < accept probability
    emit_u    one uniform for the token that the target emits; use pick()
    The committed list always has n + 1 tokens.
    """
    raise NotImplementedError("HINT: what happens to every draft after the first rejection?")


def pick(dist, u: float) -> int:
    """Provided. Token whose slice of [0, 1) holds u; never a zero-probability token."""
    total, last = 0.0, 0
    for token, pr in enumerate(dist):
        if pr > 0:
            total, last = total + pr, token
            if u < total:
                return token
    return last
