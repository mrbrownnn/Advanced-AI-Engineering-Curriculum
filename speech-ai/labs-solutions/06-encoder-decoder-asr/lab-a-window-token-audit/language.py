"""Reference: language detection and language policy (Lesson 6.3). You write this file."""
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
    codes = list(table.languages)
    e = np.exp(logits - logits.max())
    lang = e[[table.languages[c] for c in codes]]
    best = int(lang.argmax())
    return codes[best], float(lang[best] / lang.sum()), float(lang.sum() / e.sum())


def choose_languages(window_logits: list[np.ndarray], table: TokenTable, policy: str,
                     forced: str | None = None) -> list[str]:
    """The language used for each window.

    once        what transcribe() does when no language is given (Lesson 6.3)
    per_window  detect again for every window
    forced      use `forced`; ValueError when it is missing or not in the table
    Any other policy: ValueError.
    """
    if policy == "forced":
        if forced not in table.languages:
            raise ValueError(f"forced language {forced!r} is not in this checkpoint")
        return [forced] * len(window_logits)
    if policy == "once":
        first = detect_language(window_logits[0], table)[0] if window_logits else ""
        return [first] * len(window_logits)
    if policy == "per_window":
        return [detect_language(z, table)[0] for z in window_logits]
    raise ValueError(f"unknown policy {policy!r}")
