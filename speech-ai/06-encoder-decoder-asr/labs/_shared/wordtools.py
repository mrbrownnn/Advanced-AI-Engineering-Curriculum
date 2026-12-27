"""Provided word-level edit distance, shared by the labs of this module. Not an exercise."""
from __future__ import annotations

import numpy as np


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Fewest substitutions, insertions and deletions that turn ref into hyp."""
    codes = {w: i for i, w in enumerate(dict.fromkeys([*ref, *hyp]))}
    h = np.array([codes[w] for w in hyp], dtype=int)
    steps = np.arange(len(hyp) + 1)
    row = steps.copy()
    for w in ref:
        best = row + 1                                              # delete w
        best[1:] = np.minimum(best[1:], row[:-1] + (h != codes[w]))  # match or substitute
        row = np.minimum.accumulate(best - steps) + steps            # insert
    return int(row[-1])


def wer(ref: list[str], hyp: list[str]) -> float:
    """Edit distance over reference words. NaN when there is no reference word."""
    return edit_distance(ref, hyp) / len(ref) if ref else float("nan")
