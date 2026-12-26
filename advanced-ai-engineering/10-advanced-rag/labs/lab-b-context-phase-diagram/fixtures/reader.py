"""A synthetic reader. It stands in for a language model; it is NOT a model of any real one.

ASSUMPTIONS (all of them inputs you can change):
1. Without every required fact in the context, the answer is wrong. No parametric memory.
2. With them, P(correct) = base * worst position weight * distractor^(irrelevant chunks),
   halved if an outdated version of a required fact is also in the context.
3. The position weight depends on `profile`:
     flat   : 1 everywhere
     ends   : 1 at both ends, falling to 0.6 in the middle
     recency: rises from 0.6 (first) to 1 (last)
4. On a no-answer case it abstains correctly with P = 0.95 * distractor^(chunks shown).
Because of 3, "which order wins" is an ASSUMPTION of each profile. Compare across profiles.
Each case has one fixed random draw, so comparisons between cells are paired.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Assumptions:
    profile: str = "flat"
    base: float = 0.95
    distractor: float = 0.98


def position_weight(profile: str, i: int, n: int) -> float:
    x = i / (n - 1) if n > 1 else 1.0
    if profile == "flat" or n == 1:
        return 1.0
    if profile == "ends":
        return 0.6 + 0.4 * abs(2 * x - 1)
    if profile == "recency":
        return 0.6 + 0.4 * x
    raise ValueError(profile)


def p_correct(required, context, a: Assumptions) -> float:
    n = len(context)
    if not required:
        return a.base * a.distractor ** n
    weights = []
    for fact in required:
        at = [position_weight(a.profile, i, n) for i, c in enumerate(context) if fact in c.facts]
        if not at:
            return 0.0
        weights.append(max(at))
    irrelevant = sum(not (c.facts & required) for c in context)
    p = a.base * min(weights) * a.distractor ** irrelevant
    old = {"old:" + f for f in required}
    return p / 2 if any(c.facts & old for c in context) else p


def answer_is_correct(case, context, a: Assumptions, seed: int = 0) -> bool:
    return random.Random(f"{seed}:{case.case_id}").random() < p_correct(case.required, context, a)
