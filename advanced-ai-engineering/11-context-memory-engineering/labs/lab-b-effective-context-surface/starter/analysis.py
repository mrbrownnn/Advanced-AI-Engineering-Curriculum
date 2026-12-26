"""Scoring, uncertainty, interaction and envelope for the phase surface (Lesson 11.2).

Fill the functions that raise NotImplementedError.
A *row* is one trial: a dict with the design factors, "seed" (the paired unit), and "outcome".
"""
from __future__ import annotations

import math  # noqa: F401
from collections import defaultdict  # noqa: F401

import numpy as np  # noqa: F401

UNKNOWN = "unknown"


def classify(expected: str, answer: str) -> str:
    """One of four outcomes.

    "correct"    the expected value, or "unknown" when no answer exists
    "abstained"  "unknown" although an answer exists
    "invented"   a value although no answer exists
    "wrong"      a wrong value although an answer exists
    """
    raise NotImplementedError('HINT: split on whether an answer exists before you compare strings')


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (n >= 1), clipped to [0, 1]."""
    raise NotImplementedError('HINT: centre (p + z^2/2n) / (1 + z^2/n); it must stay informative at k = 0 and k = n')


def surface(rows: list[dict], by: tuple[str, ...]) -> dict[tuple, dict]:
    """{cell key: {"n", "k", "rate", "lo", "hi"}}; key = values of `by` in order, k = correct trials."""
    raise NotImplementedError('HINT: group, count, then attach the interval; a rate without n cannot be compared')


def interaction(rows: list[dict], a: str, a_levels: tuple, b: str, b_levels: tuple,
                n_boot: int = 1000, seed: int = 0) -> dict:
    """Does the effect of `a` depend on `b`? Difference of differences on the success rate.

    With rate(x, y) = success at a=x, b=y, a_levels = (a0, a1) and b_levels = (b0, b1):
        estimate = [rate(a1,b1) - rate(a0,b1)] - [rate(a1,b0) - rate(a0,b0)]
    Return {"estimate", "lo", "hi"} with a 95% percentile bootstrap interval that resamples whole
    seeds, because the four cells share seeds. Each seed must occur in all four cells; raise
    ValueError otherwise. If a seed has several rows in a cell, average them first.
    """
    raise NotImplementedError('HINT: reduce each seed to ONE number, then resample those numbers')


def envelope(rows: list[dict], target: float) -> int:
    """Longest tested length that is safe at every tested position; 0 if none is.

    A length is safe when, at every position, the LOWER Wilson bound of the success rate is at
    least target. The envelope ends at the first unsafe length: a longer length that happens to
    pass does not extend it. Rows are for one task, one revision and one noise level.
    """
    raise NotImplementedError('HINT: which position decides, the average one or the worst one? And what does a gap mean?')
