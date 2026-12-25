"""Reference: PSI with an explicit bin and zero policy, and slice harm (Lesson 8.3)."""
from __future__ import annotations

import numpy as np


def quantile_edges(reference, bins: int) -> np.ndarray:
    return np.quantile(np.asarray(reference, float), np.arange(1, bins) / bins)


def bin_counts(values, edges) -> np.ndarray:
    return np.bincount(np.searchsorted(edges, np.asarray(values, float), side="right"), minlength=len(edges) + 1)


def merge_bins(counts, groups) -> np.ndarray:
    counts = np.asarray(counts)
    if sorted(i for g in groups for i in g) != list(range(len(counts))):
        raise ValueError("groups must use every bin exactly once")
    return np.array([counts[list(g)].sum() for g in groups])


def psi(current, reference, eps: float = 0.0) -> float:
    c, r = np.asarray(current, float), np.asarray(reference, float)
    if len(c) != len(r):
        raise ValueError("histograms must share the same bins")
    p, q = (c + eps) / (c + eps).sum(), (r + eps) / (r + eps).sum()
    if (p <= 0).any() or (q <= 0).any():
        raise ValueError("empty bin: PSI is undefined without a zero policy")
    return float(((p - q) * np.log(p / q)).sum())


def slice_errors(batch) -> dict[str, tuple[int, float]]:
    wrong = np.asarray(batch["y"]) != np.asarray(batch["yhat"])
    out = {"all": (len(wrong), float(wrong.mean()))}
    for s in np.unique(batch["slice"]):
        mask = np.asarray(batch["slice"]) == s
        out[str(s)] = (int(mask.sum()), float(wrong[mask].mean()))
    return out


def is_harmful(reference, current, overall_tol: float = 0.02, slice_tol: float = 0.10) -> bool:
    a, b = slice_errors(reference), slice_errors(current)
    if b["all"][1] - a["all"][1] > overall_tol:
        return True
    return any(b[s][1] - a[s][1] > slice_tol for s in a if s != "all" and s in b)
