"""Error counts and intervals shared by the Module 05 labs. Not part of any exercise."""
from __future__ import annotations

import numpy as np


def edit_counts(ref, hyp) -> tuple[int, int, int]:
    """(substitutions, insertions, deletions) of a minimum-edit alignment of two sequences."""
    prev = [(j, 0, j, 0) for j in range(len(hyp) + 1)]            # (cost, S, I, D)
    for i, r in enumerate(ref, 1):
        row = [(i, 0, 0, i)]
        for j, h in enumerate(hyp, 1):
            c, s, n, d = prev[j - 1]
            best = (c, s, n, d) if r == h else (c + 1, s + 1, n, d)
            c, s, n, d = row[j - 1]
            best = min(best, (c + 1, s, n + 1, d))
            c, s, n, d = prev[j]
            row.append(min(best, (c + 1, s, n, d + 1)))
        prev = row
    return prev[-1][1:]


def error_rates(pairs) -> dict:
    """Pooled rates over (ref, hyp) pairs. Denominator: reference tokens."""
    s, i, d = np.sum([edit_counts(r, h) for r, h in pairs], axis=0)
    n = sum(len(r) for r, _ in pairs)
    return {"wer": float(s + i + d) / n, "sub": float(s) / n, "ins": float(i) / n, "del": float(d) / n}


def bootstrap(values, stat=np.mean, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap over the rows of `values`; stat maps an array of rows to a number."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    draws = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    return tuple(float(x) for x in np.percentile(draws, [2.5, 97.5]))


def wer_interval(pairs, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap over utterances for the pooled error rate."""
    rows = [(sum(edit_counts(r, h)), len(r)) for r, h in pairs]
    return bootstrap(rows, lambda a: a[:, 0].sum() / a[:, 1].sum(), seed=seed)
