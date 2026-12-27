"""The CTC objective in log space (Lesson 5.1)."""
from __future__ import annotations

import numpy as np


def collapse(path, blank: int = 0) -> list[int]:
    return [int(c) for i, c in enumerate(path) if c != blank and (i == 0 or c != path[i - 1])]


def extend(target, blank: int = 0) -> list[int]:
    out = [blank]
    for c in target:
        out += [int(c), blank]
    return out


def min_frames(target) -> int:
    return len(target) + sum(a == b for a, b in zip(target, target[1:]))


def log_likelihood(log_probs, target, blank: int = 0) -> float:
    log_probs = np.asarray(log_probs, dtype=float)
    target = [int(c) for c in target]
    if blank in target:
        raise ValueError(f"target contains the blank index {blank}")
    ext = np.array(extend(target, blank))
    skip = np.zeros(len(ext), dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    alpha = np.full(len(ext), -np.inf)
    alpha[:2] = log_probs[0, ext[:2]]
    for frame in log_probs[1:]:
        step = np.concatenate([[-np.inf], alpha[:-1]])
        jump = np.concatenate([[-np.inf, -np.inf], alpha])[:len(ext)]
        alpha = np.logaddexp(alpha, step)
        alpha = np.where(skip, np.logaddexp(alpha, jump), alpha) + frame[ext]
    return float(np.logaddexp.reduce(alpha[-2:]))
