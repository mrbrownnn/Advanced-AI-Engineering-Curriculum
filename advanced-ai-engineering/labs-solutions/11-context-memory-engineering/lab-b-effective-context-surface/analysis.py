"""Scoring, uncertainty, interaction and envelope for the phase surface (Lesson 11.2).

Reference implementation.
A *row* is one trial: a dict with the design factors, "seed" (the paired unit), and "outcome".
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

UNKNOWN = "unknown"


def classify(expected: str, answer: str) -> str:
    """One of four outcomes.

    "correct"    the expected value, or "unknown" when no answer exists
    "abstained"  "unknown" although an answer exists
    "invented"   a value although no answer exists
    "wrong"      a wrong value although an answer exists
    """
    if answer == expected:
        return "correct"
    if expected == UNKNOWN:
        return "invented"
    return "abstained" if answer == UNKNOWN else "wrong"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (n >= 1), clipped to [0, 1]."""
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, c - h), min(1.0, c + h)


def surface(rows: list[dict], by: tuple[str, ...]) -> dict[tuple, dict]:
    """{cell key: {"n", "k", "rate", "lo", "hi"}}; key = values of `by` in order, k = correct trials."""
    cells: dict[tuple, list[int]] = defaultdict(list)
    for r in rows:
        cells[tuple(r[f] for f in by)].append(r["outcome"] == "correct")
    out = {}
    for key, v in cells.items():
        lo, hi = wilson(sum(v), len(v))
        out[key] = {"n": len(v), "k": sum(v), "rate": sum(v) / len(v), "lo": lo, "hi": hi}
    return out


def interaction(rows: list[dict], a: str, a_levels: tuple, b: str, b_levels: tuple,
                n_boot: int = 1000, seed: int = 0) -> dict:
    """Does the effect of `a` depend on `b`? Difference of differences on the success rate.

    With rate(x, y) = success at a=x, b=y, a_levels = (a0, a1) and b_levels = (b0, b1):
        estimate = [rate(a1,b1) - rate(a0,b1)] - [rate(a1,b0) - rate(a0,b0)]
    Return {"estimate", "lo", "hi"} with a 95% percentile bootstrap interval that resamples whole
    seeds, because the four cells share seeds. Each seed must occur in all four cells; raise
    ValueError otherwise. If a seed has several rows in a cell, average them first.
    """
    cell: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r[a] in a_levels and r[b] in b_levels:
            cell[r["seed"]][(r[a], r[b])].append(r["outcome"] == "correct")
    (a0, a1), (b0, b1) = a_levels, b_levels
    per_seed = []
    for s, c in cell.items():
        if len(c) != 4:
            raise ValueError(f"seed {s} is missing a cell; the design is not crossed")
        m = {k: sum(v) / len(v) for k, v in c.items()}
        per_seed.append(m[a1, b1] - m[a0, b1] - m[a1, b0] + m[a0, b0])
    if not per_seed:
        raise ValueError("no rows at these levels")
    x = np.array(per_seed, dtype=float)
    boots = x[np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"estimate": float(x.mean()), "lo": float(lo), "hi": float(hi)}


def envelope(rows: list[dict], target: float) -> int:
    """Longest tested length that is safe at every tested position; 0 if none is.

    A length is safe when, at every position, the LOWER Wilson bound of the success rate is at
    least target. The envelope ends at the first unsafe length: a longer length that happens to
    pass does not extend it. Rows are for one task, one revision and one noise level.
    """
    s = surface(rows, ("length", "position"))
    best = 0
    for length in sorted({k[0] for k in s}):
        if min(c["lo"] for k, c in s.items() if k[0] == length) < target:
            break
        best = length
    return best
