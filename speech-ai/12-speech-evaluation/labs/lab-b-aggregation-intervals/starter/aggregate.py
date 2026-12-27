"""Five aggregation rules on the same raw counts (Lesson 12.3). You write the bodies.

`errors` and `words` are integer arrays with one entry per utterance; words > 0. Rates are
fractions.
"""
from __future__ import annotations

import numpy as np


def pooled(errors, words) -> float:
    """Total errors over total reference words."""
    raise NotImplementedError("HINT: add first, divide once.")


def utterance_mean(errors, words) -> float:
    """Unweighted mean of per-utterance WER."""
    raise NotImplementedError("HINT: one rate per utterance, whatever its length.")


def filtered_mean(errors, words, limit: float = 0.5) -> tuple[float, int]:
    """(mean of per-utterance WER over utterances with WER <= limit, number dropped).

    The seed-tts-eval rule. If nothing is left, the mean is nan.
    """
    raise NotImplementedError("HINT: return the number of dropped utterances too. Is the limit itself kept?")


def group_mean(errors, words, groups) -> float:
    """Pooled WER inside each group, then the unweighted mean over groups.

    With speakers as groups this is sclite's "Mean" row; with datasets, the leaderboard average.
    """
    raise NotImplementedError("HINT: which words does a small group's rate depend on?")


def top_group_share(errors, groups) -> tuple[object, float]:
    """(group with the most errors, its fraction of all errors)."""
    raise NotImplementedError("HINT: who owns the errors?")
