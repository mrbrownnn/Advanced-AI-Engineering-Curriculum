"""Reference: paired evaluation of re-synthesized clips."""
from __future__ import annotations

import numpy as np

from melspec import log_mel


def mel_l1(x: np.ndarray, y: np.ndarray, contract) -> float:
    a, b = log_mel(x, contract), log_mel(y, contract)
    n = min(a.shape[1], b.shape[1])
    return float(np.abs(a[:, :n] - b[:, :n]).mean())


def log_f0_rmse(f0_ref: np.ndarray, f0_out: np.ndarray) -> float:
    both = (f0_ref > 0) & (f0_out > 0)
    if not both.any():
        return float("nan")
    return float(np.sqrt(np.mean(np.log(f0_out[both] / f0_ref[both]) ** 2)))


def voicing_error(f0_ref: np.ndarray, f0_out: np.ndarray) -> float:
    return float(np.mean((f0_ref > 0) != (f0_out > 0)))


def paired_interval(a, b, groups, seed: int = 0) -> tuple[float, float, float]:
    d, groups = np.asarray(b, float) - np.asarray(a, float), np.asarray(groups)
    names = np.unique(groups)
    sums = np.array([[d[groups == g].sum(), (groups == g).sum()] for g in names])
    pick = np.random.default_rng(seed).integers(0, len(names), (1000, len(names)))
    total = sums[pick].sum(axis=1)
    low, high = np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975])
    return float(d.mean()), float(low), float(high)
