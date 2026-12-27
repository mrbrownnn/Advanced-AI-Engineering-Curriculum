"""Reference: from token times to a tolerance report. You write this file."""
from __future__ import annotations

import numpy as np

TOLERANCES = (0.02, 0.05, 0.10, 0.20)


def word_starts(token_starts: np.ndarray, word_of_token: list[int]) -> np.ndarray:
    """Start of each word: the start of its first token. Words are numbered 0, 1, 2, ... in order."""
    return np.array([token_starts[word_of_token.index(w)] for w in range(max(word_of_token) + 1)])


def tolerance_curve(errors: np.ndarray, tolerances=TOLERANCES) -> dict[float, tuple[int, int]]:
    """{tolerance: (words with |error| <= tolerance, all words)}. Errors are signed seconds.

    Add 1e-9 to the tolerance, because an error of 0.02 s is not exact as a float.
    """
    a = np.abs(errors)
    return {t: (int((a <= t + 1e-9).sum()), len(a)) for t in tolerances}


def after_pause(starts: np.ndarray, ends: np.ndarray, min_pause: float = 0.5) -> np.ndarray:
    """Boolean per word: does at least min_pause seconds of silence come before it?

    Uses reference times. For the first word, the silence counts from time 0. Allow 1e-9.
    """
    return starts - np.r_[0.0, ends[:-1]] >= min_pause - 1e-9


def head_scores(heads: dict, spans: list[tuple[float, float]], margin: float = 0.1) -> dict:
    """{head: mean over tokens of the share of attention that falls near the token's true span}.

    heads maps a (layer, head) pair to a (tokens, positions) matrix. spans gives each row's
    reference (start, end) in seconds. Position j is near when start - margin <= j / 50 < end
    + margin. The share is the row's near weight over the row's total weight.
    """
    out = {}
    for key, w in heads.items():
        t = np.arange(w.shape[1]) / 50
        out[key] = float(np.mean([row[(t >= a - margin) & (t < b + margin)].sum() / row.sum()
                                  for row, (a, b) in zip(w, spans, strict=True)]))
    return out


def best_heads(scores: list[dict], k: int) -> list:
    """The k heads with the highest mean score over calibration clips. Ties: smaller pair first."""
    mean = {h: np.mean([s[h] for s in scores]) for h in scores[0]}
    return sorted(mean, key=lambda h: (-mean[h], h))[:k]
