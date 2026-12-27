"""Linear probes on codes, honest splits, a floor, and paired intervals. NumPy only."""
from __future__ import annotations

import numpy as np


def one_hot(codes: np.ndarray, size: int) -> np.ndarray:
    """codes [N, Q] -> floats [N, Q * size]. Column q * size + k is 1 when level q chose k."""
    raise NotImplementedError("HINT: a code index is a name, not a quantity.")


def histograms(codes: np.ndarray, groups: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """One row per group (utterance): the mean of one_hot over its frames.

    Returns (group ids in ascending order [G], features [G, Q * size]).
    """
    raise NotImplementedError("HINT: a speaker is a property of the utterance, so give it one row.")


def split_groups(groups: np.ndarray, held_out: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean test mask [N]. Whole groups go to one side. The number of test groups is
    round(held_out * number of groups), at least 1 and at most all but one."""
    raise NotImplementedError("HINT: draw group ids, not rows. Neighbouring frames are near copies.")


def fit_probe(x: np.ndarray, y: np.ndarray, classes: int, ridge: float = 1.0) -> np.ndarray:
    """Linear probe [features + 1, classes]: ridge regression from x plus a constant column
    (last) to one-hot labels. The ridge applies to every weight except the constant's."""
    raise NotImplementedError("HINT: solve (X'X + ridge * D) W = X'Y. What is the last entry of the diagonal D?")


def predict(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Class with the largest score for each row."""
    raise NotImplementedError("HINT: use the same constant column as in fit_probe.")


def shuffled(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Whole rows (frames) in random order: same code statistics, no link to the labels."""
    raise NotImplementedError("HINT: levels of one frame stay together.")


def paired_interval(a: np.ndarray, b: np.ndarray, groups: np.ndarray, rng: np.random.Generator,
                    draws: int = 1000) -> tuple[float, float, float]:
    """Mean of a - b with a 95% percentile bootstrap interval (difference, low, high).

    a, b [N]: scores of two systems on the same rows. Each draw resamples whole groups with
    replacement. The statistic is the mean over all rows of the drawn groups.
    """
    raise NotImplementedError("HINT: keep the pairs and resample the independent unit. Sums per group are enough.")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors."""
    raise NotImplementedError("HINT: dot product over the product of the norms.")
