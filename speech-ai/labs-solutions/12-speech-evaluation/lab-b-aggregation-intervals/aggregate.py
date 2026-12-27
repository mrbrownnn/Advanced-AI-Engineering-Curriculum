"""Five aggregation rules on the same raw counts (Lesson 12.3). You write the bodies.

`errors` and `words` are integer arrays with one entry per utterance; words > 0. Rates are
fractions.
"""
from __future__ import annotations

import numpy as np


def pooled(errors, words) -> float:
    """Total errors over total reference words."""
    return float(np.sum(errors) / np.sum(words))


def utterance_mean(errors, words) -> float:
    """Unweighted mean of per-utterance WER."""
    return float(np.mean(np.asarray(errors) / np.asarray(words)))


def filtered_mean(errors, words, limit: float = 0.5) -> tuple[float, int]:
    """(mean of per-utterance WER over utterances with WER <= limit, number dropped).

    The seed-tts-eval rule. If nothing is left, the mean is nan.
    """
    rate = np.asarray(errors) / np.asarray(words)
    kept = rate[rate <= limit]
    return (float(kept.mean()) if len(kept) else float("nan")), int(len(rate) - len(kept))


def group_mean(errors, words, groups) -> float:
    """Pooled WER inside each group, then the unweighted mean over groups.

    With speakers as groups this is sclite's "Mean" row; with datasets, the leaderboard average.
    """
    errors, words, groups = map(np.asarray, (errors, words, groups))
    return float(np.mean([pooled(errors[groups == g], words[groups == g]) for g in np.unique(groups)]))


def top_group_share(errors, groups) -> tuple[object, float]:
    """(group with the most errors, its fraction of all errors)."""
    ids, inverse = np.unique(np.asarray(groups), return_inverse=True)
    total = np.bincount(inverse, weights=np.asarray(errors))
    return ids[total.argmax()], float(total.max() / total.sum())
