"""language detection and language policy (Lesson 6.3). You write this file."""
from __future__ import annotations

import numpy as np

from tokens import TokenTable

POLICIES = ("once", "per_window", "forced")


def detect_language(logits: np.ndarray, table: TokenTable) -> tuple[str, float, float]:
    """Return (language, probability after the mask, language mass before the mask).

    logits holds one value per vocabulary id: the first decoder step after sot.
    "Probability after the mask" renormalizes over language tokens only. "Mass before the
    mask" is the total softmax probability of all language tokens over the full vocabulary.
    Subtract the maximum before exp. The lowest id wins a tie.
    """
    raise NotImplementedError("HINT: Two softmaxes over different sets. Which one does the reference code report?")


def choose_languages(window_logits: list[np.ndarray], table: TokenTable, policy: str,
                     forced: str | None = None) -> list[str]:
    """The language used for each window.

    once        what transcribe() does when no language is given (Lesson 6.3)
    per_window  detect again for every window
    forced      use `forced`; ValueError when it is missing or not in the table
    Any other policy: ValueError.
    """
    raise NotImplementedError("HINT: How many times does the reference code run detection on a one-hour file?")
