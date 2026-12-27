"""Does a predictor reproduce the listeners? (Lesson 12.5). You write the bodies."""
from __future__ import annotations

import numpy as np


def predicted_mos(frame_outputs) -> float:
    """2 * mean(o_f) + 3. Do not clip: a value outside 1..5 is a warning worth seeing."""
    raise NotImplementedError("HINT: o = 0 is the middle of the scale.")


def ranks(values) -> np.ndarray:
    """Ranks from 1 (smallest). Equal values share the average of their ranks."""
    raise NotImplementedError("HINT: count the values below, then share the ties.")


def srcc(a, b) -> float:
    """Spearman correlation: the Pearson correlation of the ranks. nan if either side is constant."""
    raise NotImplementedError("HINT: the formula with sum(d^2) is wrong when there are ties.")


def system_means(scores) -> np.ndarray:
    """One mean per system. scores[system] holds all ratings or item scores of that system."""
    raise NotImplementedError("HINT: systems may have different numbers of items.")


def largest_gaps(predicted, listener, k: int = 3) -> list[tuple[int, int, float]]:
    """The k items with the largest |predicted - listener|, as (system, item, predicted - listener).

    Both arrays are [systems, items]; the listener value is the mean over listeners. Largest first.
    """
    raise NotImplementedError("HINT: sort by size, report with sign.")
