"""Does a predictor reproduce the listeners? (Lesson 12.5). You write the bodies."""
from __future__ import annotations

import numpy as np


def predicted_mos(frame_outputs) -> float:
    """2 * mean(o_f) + 3. Do not clip: a value outside 1..5 is a warning worth seeing."""
    return float(2 * np.mean(frame_outputs) + 3)


def ranks(values) -> np.ndarray:
    """Ranks from 1 (smallest). Equal values share the average of their ranks."""
    v = np.asarray(values, float)
    return np.array([(v < x).sum() + ((v == x).sum() + 1) / 2 for x in v])


def srcc(a, b) -> float:
    """Spearman correlation: the Pearson correlation of the ranks. nan if either side is constant."""
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    norm = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / norm) if norm > 0 else float("nan")


def system_means(scores) -> np.ndarray:
    """One mean per system. scores[system] holds all ratings or item scores of that system."""
    return np.array([np.mean(s) for s in scores])


def largest_gaps(predicted, listener, k: int = 3) -> list[tuple[int, int, float]]:
    """The k items with the largest |predicted - listener|, as (system, item, predicted - listener).

    Both arrays are [systems, items]; the listener value is the mean over listeners. Largest first.
    """
    gap = np.asarray(predicted, float) - np.asarray(listener, float)
    order = np.argsort(-np.abs(gap), axis=None, kind="stable")[:k]
    return [(int(s), int(i), float(gap[s, i])) for s, i in zip(*np.unravel_index(order, gap.shape))]
