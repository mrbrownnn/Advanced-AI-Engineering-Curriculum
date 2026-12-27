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
    raise NotImplementedError("HINT: fill an (N+1) x (M+1) table. What does each cell need to remember besides the cost?")


def wer(c: Counts) -> float:
    """(S + D + I) / N. Raises ValueError when N = 0: an insertion count is not a rate."""
    raise NotImplementedError("HINT: which tokens are in the denominator?")


def mer(c: Counts) -> float:
    """(S + D + I) / (H + S + D + I). Raises ValueError when that denominator is 0."""
    raise NotImplementedError("HINT: which count does the denominator add?")


def tokens(text: str, unit: str = "word", keep_spaces: bool = True) -> list[str]:
    """unit "word": split on whitespace. unit "char": one token per character; an interior
    space is a token too unless keep_spaces is False. Spaces at the ends never count."""
    raise NotImplementedError("HINT: list(\"a b\") has three elements.")


def score(pairs, normalizer, unit: str = "word", keep_spaces: bool = True) -> Report:
    """Score (reference, hypothesis) pairs. `normalizer` is a normalizers.Normalizer.

    Items whose reference is empty AFTER normalization go to n_empty / empty_insertions and
    never into `total`. Every input pair must be accounted for in the report.
    """
    raise NotImplementedError("HINT: add counts first and divide last. Which list decides whether an item is empty?")


def paired_interval(a: Report, b: Report, seed: int = 0, replicates: int = 1000) -> tuple[float, float, float]:
    """(point, low, high) of pooled WER(b) - WER(a) for two systems on the same references.

    95% percentile bootstrap over utterances: draw one set of indices per replicate and use it
    for both systems. low and high are the sorted replicates at ranks ceil(0.025 B) and
    ceil(0.975 B), counted from 1. Skip items with an empty reference. Raises ValueError when
    the reports do not come from the same references and the same normalizer.
    """
    raise NotImplementedError("HINT: both systems have the same denominator. What single number per utterance do you need?")
