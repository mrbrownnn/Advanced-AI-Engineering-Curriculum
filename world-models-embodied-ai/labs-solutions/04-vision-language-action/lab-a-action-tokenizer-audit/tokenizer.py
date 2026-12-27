"""Uniform action bins, one set of bounds per dimension (Lesson WM4.2)."""
from __future__ import annotations

import numpy as np


def fit_bounds(train: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    if method == "minmax":
        lo, hi = train.min(axis=0), train.max(axis=0)
    elif method == "percentile":
        lo, hi = np.quantile(train, [0.01, 0.99], axis=0)
    else:
        raise ValueError(f"unknown method {method!r}")
    if np.any(hi <= lo):
        raise ValueError(f"zero-width bounds in dimensions {np.flatnonzero(hi <= lo).tolist()}")
    return lo, hi


def encode(actions, lo, hi, bins: int) -> np.ndarray:
    width = (hi - lo) / bins
    k = np.floor((np.clip(actions, lo, hi) - lo) / width).astype(int)
    return np.minimum(k, bins - 1)


def decode(tokens, lo, hi, bins: int) -> np.ndarray:
    return lo + (np.asarray(tokens) + 0.5) * (hi - lo) / bins


def audit(actions: np.ndarray, lo, hi, bins: int) -> dict[str, np.ndarray]:
    error = decode(encode(actions, lo, hi, bins), lo, hi, bins) - actions
    return {"mean_abs": np.abs(error).mean(axis=0), "max_abs": np.abs(error).max(axis=0),
            "signed_mean": error.mean(axis=0),
            "clip_rate": ((actions < lo) | (actions > hi)).mean(axis=0)}
