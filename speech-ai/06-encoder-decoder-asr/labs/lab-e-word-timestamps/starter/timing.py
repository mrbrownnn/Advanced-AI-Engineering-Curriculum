"""from token times to a tolerance report. You write this file."""
from __future__ import annotations

import numpy as np

TOLERANCES = (0.02, 0.05, 0.10, 0.20)


def word_starts(token_starts: np.ndarray, word_of_token: list[int]) -> np.ndarray:
    """Start of each word: the start of its first token. Words are numbered 0, 1, 2, ... in order."""
    raise NotImplementedError("HINT: A word can have several tokens.")


def tolerance_curve(errors: np.ndarray, tolerances=TOLERANCES) -> dict[float, tuple[int, int]]:
    """{tolerance: (words with |error| <= tolerance, all words)}. Errors are signed seconds.

    Add 1e-9 to the tolerance, because an error of 0.02 s is not exact as a float.
    """
    raise NotImplementedError("HINT: Too early and too late are both errors.")


def after_pause(starts: np.ndarray, ends: np.ndarray, min_pause: float = 0.5) -> np.ndarray:
    """Boolean per word: does at least min_pause seconds of silence come before it?

    Uses reference times. For the first word, the silence counts from time 0. Allow 1e-9.
    """
    raise NotImplementedError("HINT: The pause belongs to the word that follows it.")


def head_scores(heads: dict, spans: list[tuple[float, float]], margin: float = 0.1) -> dict:
    """{head: mean over tokens of the share of attention that falls near the token's true span}.

    heads maps a (layer, head) pair to a (tokens, positions) matrix. spans gives each row's
    reference (start, end) in seconds. Position j is near when start - margin <= j / 50 < end
    + margin. The share is the row's near weight over the row's total weight.
    """
    raise NotImplementedError("HINT: A head that tracks the audio puts its weight where the token is spoken.")


def best_heads(scores: list[dict], k: int) -> list:
    """The k heads with the highest mean score over calibration clips. Ties: smaller pair first."""
    raise NotImplementedError("HINT: Average over clips first, then rank.")
