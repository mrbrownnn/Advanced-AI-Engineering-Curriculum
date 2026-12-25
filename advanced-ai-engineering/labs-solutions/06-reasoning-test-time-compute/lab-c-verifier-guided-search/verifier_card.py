"""Verifier validation against labels the verifier did not produce (Lesson 6.4)."""
from __future__ import annotations

import numpy as np


def selection_report(items: list[dict]) -> dict:
    """Item-level accounting on FIXED candidate sets.

    items: {"has_correct": bool, "outcome": "correct" | "wrong" | "abstain"} per item.
    oracle     share of items whose set holds a correct candidate
    selected   share of ALL items with a correct delivered answer
    given_opportunity  selected-correct items / items with a correct candidate (None if none)
    gap        oracle - selected
    abstained  share of items with no delivered answer; not counted as wrong
    wrong      share of items with a wrong delivered answer
    ValueError if an item is "correct" while has_correct is False: labels are inconsistent.
    """
    if any(i["outcome"] == "correct" and not i["has_correct"] for i in items):
        raise ValueError("a selected answer cannot be correct when the set has no correct candidate")
    n = len(items)
    has = sum(i["has_correct"] for i in items)
    sel = sum(i["outcome"] == "correct" for i in items)
    return {"n": n, "oracle": has / n, "selected": sel / n, "given_opportunity": sel / has if has else None,
            "gap": (has - sel) / n, "abstained": sum(i["outcome"] == "abstain" for i in items) / n,
            "wrong": sum(i["outcome"] == "wrong" for i in items) / n}


def confusion(scores: list[float], labels: list[bool], threshold: float) -> dict:
    """Candidate-level accept/reject table; accept when score >= threshold.

    Returns tp, fp, fn, tn, precision, recall, fpr. A rate with denominator 0 is None.
    """
    acc, y = np.asarray(scores) >= threshold, np.asarray(labels, bool)
    tp, fp, fn, tn = (int(v) for v in ((acc & y).sum(), (acc & ~y).sum(), (~acc & y).sum(), (~acc & ~y).sum()))
    div = lambda a, b: a / b if b else None  # noqa: E731
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": div(tp, tp + fp),
            "recall": div(tp, tp + fn), "fpr": div(fp, fp + tn)}


def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """P(a random correct candidate scores above a random wrong one), ties count one half.

    None when one class is missing.
    """
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], np.sort(s[~y])
    if not len(pos) or not len(neg):
        return None
    below, upto = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    return float((below + upto).mean() / 2 / len(neg))


def calibration_table(scores: list[float], labels: list[bool], bins: int = 10) -> list[dict]:
    """Equal-width bins on [0, 1]; score 1.0 belongs to the last bin; empty bins are left out.

    Each entry: {"low", "high", "n", "mean_score", "accuracy"}.
    """
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    idx = np.minimum((s * bins).astype(int), bins - 1)
    return [{"low": b / bins, "high": (b + 1) / bins, "n": int((idx == b).sum()),
             "mean_score": float(s[idx == b].mean()), "accuracy": float(y[idx == b].mean())}
            for b in range(bins) if (idx == b).any()]


def expected_calibration_error(table: list[dict]) -> float:
    """Mean of |mean_score - accuracy| over bins, weighted by the bin's candidate count."""
    n = sum(t["n"] for t in table)
    return sum(t["n"] * abs(t["mean_score"] - t["accuracy"]) for t in table) / n


def score_quality_gap(scores: list[float], correct: list[bool]) -> float:
    """Mean score of the SELECTED answers minus their accuracy. Positive = overconfident."""
    return float(np.mean(scores) - np.mean(np.asarray(correct, float)))


def gap_growth_ci(low: list[tuple[float, bool]], high: list[tuple[float, bool]], *, seed: int,
                  n_boot: int = 2000) -> tuple[float, float, float]:
    """(estimate, lo, hi): growth of the score-quality gap from low to high search pressure.

    low[i] and high[i] are (selected score, correct) for the SAME item i at two pressures.
    95% percentile bootstrap; an item's low and high values stay together. ValueError on
    different lengths.
    """
    if len(low) != len(high):
        raise ValueError("need the same items at both pressures")
    gap = lambda rows: np.array([s - float(c) for s, c in rows])  # noqa: E731
    d = gap(high) - gap(low)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [.025, .975])
    return float(d.mean()), float(lo), float(hi)
