"""Reference: HR, DR and the trade between them (Lesson 6.7). You write this file.

A rate is always reported with its counts.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Rate:
    count: int
    total: int

    @property
    def value(self) -> float:
        return self.count / self.total if self.total else float("nan")


def emission_rate(texts: list[str]) -> Rate:
    """HR over non-speech clips: a clip counts once if it has any word, however many."""
    return Rate(sum(bool(t.split()) for t in texts), len(texts))


def deletion_rate(references: list[str], texts: list[str]) -> Rate:
    """DR over real utterances: counts an utterance when none of its reference words is in the output.

    Invented words in the output do not make an utterance recovered.
    """
    lost = sum(not (Counter(r.split()) & Counter(t.split())) for r, t in zip(references, texts, strict=True))
    return Rate(lost, len(references))


def wilson(rate: Rate, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. It stays inside [0, 1] and is not empty at count 0."""
    n, p = rate.total, rate.value
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


@dataclass(frozen=True)
class Trade:
    fixed: int               # non-speech clips that were emitting and are now quiet
    broken: int              # non-speech clips that were quiet and now emit
    lost: int                # utterances recovered before and lost now
    gained: int              # utterances lost before and recovered now


def paired_trade(base_n: list[str], new_n: list[str], references: list[str],
                 base_s: list[str], new_s: list[str]) -> Trade:
    """Clip-by-clip changes from the baseline to a mitigation. Lists are in the same clip order."""
    emits = lambda t: bool(t.split())
    found = lambda r, t: bool(set(r.split()) & set(t.split()))
    n = [(emits(a), emits(b)) for a, b in zip(base_n, new_n, strict=True)]
    s = [(found(r, a), found(r, b)) for r, a, b in zip(references, base_s, new_s, strict=True)]
    return Trade(n.count((True, False)), n.count((False, True)), s.count((True, False)), s.count((False, True)))


def break_even_cost(a: Trade, b: Trade) -> float | None:
    """Cost of one lost utterance, in units of one invented clip, at which a and b are equal.

    Net fixes are fixed - broken. Net losses are lost - gained. Below the returned cost the
    method with more net fixes is better, above it the other one. None when one method is
    at least as good on both counts, because then no cost makes the choice depend on it.
    """
    fixes = (a.fixed - a.broken) - (b.fixed - b.broken)
    losses = (a.lost - a.gained) - (b.lost - b.gained)
    return fixes / losses if fixes * losses > 0 else None
