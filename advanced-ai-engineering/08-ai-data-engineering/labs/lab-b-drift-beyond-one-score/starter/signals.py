"""PSI with an explicit bin and zero policy, and slice harm (Lesson 8.3).

A batch is a dict of equal-length arrays: x (served feature), y (true label),
yhat (model output), slice (string).
"""
from __future__ import annotations

import numpy as np


def quantile_edges(reference, bins: int) -> np.ndarray:
    """The bins - 1 interior edges that cut `reference` into bins of about equal count.

    The outer bins are open, so no edge is needed for the minimum or maximum.
    """
    raise NotImplementedError("HINT: interior quantiles at 1/bins, 2/bins, ...")


def bin_counts(values, edges) -> np.ndarray:
    """Integer counts per bin, len(edges) + 1 of them. A value equal to an edge goes to
    the bin on its right. Every finite value lands in some bin, however extreme.
    """
    raise NotImplementedError("HINT: values outside the reference range must not be dropped; they are the interesting ones")


def merge_bins(counts, groups) -> np.ndarray:
    """Counts after merging. groups lists the old bin indices per new bin, for example [[0], [1], [2, 3]].

    ValueError unless every old bin is used exactly once.
    """
    raise NotImplementedError("HINT: sum the counts, then check that nothing was lost or used twice")


def psi(current, reference, eps: float = 0.0) -> float:
    """PSI from two count histograms over the same bins, natural log.

    eps is added to every bin of both histograms before each is normalized. If a
    share is still 0 (eps = 0), or the lengths differ, raise ValueError.
    """
    raise NotImplementedError("HINT: policy A of Worked Example 2; do not return a number for an undefined quantity")


def slice_errors(batch) -> dict[str, tuple[int, float]]:
    """{"all": (n, error), <slice>: (n, error), ...} for every slice in the batch."""
    raise NotImplementedError("HINT: report the count next to each rate; a rare slice has few rows")


def is_harmful(reference, current, overall_tol: float = 0.02, slice_tol: float = 0.10) -> bool:
    """True if overall error rose by more than overall_tol, or the error of any slice
    present in both batches rose by more than slice_tol. A fall is not harm.
    """
    raise NotImplementedError("HINT: an aggregate can hide a slice; check both")
