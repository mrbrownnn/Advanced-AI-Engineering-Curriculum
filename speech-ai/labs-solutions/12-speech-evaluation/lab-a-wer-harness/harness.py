"""The WER harness (Lessons 12.1-12.3). You write the bodies.

Rates are fractions, not percent. H, S, D, I count tokens.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Counts:
    hits: int = 0
    subs: int = 0
    dels: int = 0
    ins: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.hits + other.hits, self.subs + other.subs,
                      self.dels + other.dels, self.ins + other.ins)

    @property
    def errors(self) -> int:
        return self.subs + self.dels + self.ins

    @property
    def ref_len(self) -> int:
        return self.hits + self.subs + self.dels


@dataclass
class Report:
    """Everything a reader needs to reproduce the number."""
    normalizer: str
    version: str
    unit: str
    keep_spaces: bool
    total: Counts                       # pooled over items with a non-empty reference
    items: list = field(repr=False)     # one Counts per input pair, None where the reference is empty
    n_empty: int = 0                    # items whose reference has no token after normalization
    empty_insertions: int = 0           # hypothesis tokens on those items


def align(ref: list, hyp: list) -> Counts:
    """Counts of one minimum-cost alignment with unit costs. Either list may be empty.

    The split into S, D, I is not unique. Any minimum-cost split is accepted.
    """
    row = [(j, 0, 0, 0, j) for j in range(len(hyp) + 1)]            # cost, H, S, D, I
    for i, r in enumerate(ref, 1):
        prev, row = row, [(i, 0, 0, i, 0)]
        for j, h in enumerate(hyp, 1):
            c, H, S, D, I = prev[j - 1]
            best = (c, H + 1, S, D, I) if r == h else (c + 1, H, S + 1, D, I)
            if prev[j][0] + 1 < best[0]:
                c, H, S, D, I = prev[j]
                best = (c + 1, H, S, D + 1, I)
            if row[-1][0] + 1 < best[0]:
                c, H, S, D, I = row[-1]
                best = (c + 1, H, S, D, I + 1)
            row.append(best)
    return Counts(*row[-1][1:])


def wer(c: Counts) -> float:
    """(S + D + I) / N. Raises ValueError when N = 0: an insertion count is not a rate."""
    if c.ref_len == 0:
        raise ValueError("WER is undefined without reference tokens")
    return c.errors / c.ref_len


def mer(c: Counts) -> float:
    """(S + D + I) / (H + S + D + I). Raises ValueError when that denominator is 0."""
    if c.ref_len + c.ins == 0:
        raise ValueError("MER is undefined without tokens")
    return c.errors / (c.ref_len + c.ins)


def tokens(text: str, unit: str = "word", keep_spaces: bool = True) -> list[str]:
    """unit "word": split on whitespace. unit "char": one token per character; an interior
    space is a token too unless keep_spaces is False. Spaces at the ends never count."""
    if unit == "word":
        return text.split()
    if unit != "char":
        raise ValueError(unit)
    return [c for c in text.strip() if keep_spaces or not c.isspace()]


def score(pairs, normalizer, unit: str = "word", keep_spaces: bool = True) -> Report:
    """Score (reference, hypothesis) pairs. `normalizer` is a normalizers.Normalizer.

    Items whose reference is empty AFTER normalization go to n_empty / empty_insertions and
    never into `total`. Every input pair must be accounted for in the report.
    """
    rep = Report(normalizer.name, normalizer.version, unit, keep_spaces, Counts(), [])
    for ref, hyp in pairs:
        c = align(tokens(normalizer.fn(ref), unit, keep_spaces), tokens(normalizer.fn(hyp), unit, keep_spaces))
        if c.ref_len == 0:
            rep.n_empty += 1
            rep.empty_insertions += c.ins
            rep.items.append(None)
        else:
            rep.total += c
            rep.items.append(c)
    return rep


def paired_interval(a: Report, b: Report, seed: int = 0, replicates: int = 1000) -> tuple[float, float, float]:
    """(point, low, high) of pooled WER(b) - WER(a) for two systems on the same references.

    95% percentile bootstrap over utterances: draw one set of indices per replicate and use it
    for both systems. low and high are the sorted replicates at ranks ceil(0.025 B) and
    ceil(0.975 B), counted from 1. Skip items with an empty reference. Raises ValueError when
    the reports do not come from the same references and the same normalizer.
    """
    ident = [(r.normalizer, r.version, r.unit, r.keep_spaces, [c and c.ref_len for c in r.items]) for r in (a, b)]
    if ident[0] != ident[1]:
        raise ValueError("these two reports cannot be paired")
    kept = [(x, y) for x, y in zip(a.items, b.items) if x is not None]
    diff = np.array([y.errors - x.errors for x, y in kept])
    n = np.array([x.ref_len for x, _ in kept])
    idx = np.random.default_rng(seed).integers(len(n), size=(replicates, len(n)))
    reps = np.sort(diff[idx].sum(1) / n[idx].sum(1))
    lo, hi = (reps[math.ceil(q * replicates) - 1] for q in (0.025, 0.975))
    return float(diff.sum() / n.sum()), float(lo), float(hi)
