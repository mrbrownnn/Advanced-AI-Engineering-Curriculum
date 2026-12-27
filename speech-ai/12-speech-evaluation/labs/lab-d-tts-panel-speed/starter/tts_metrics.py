"""SIM and ASR-WER with named instruments (Lesson 12.6). You write the bodies.

Uses align() and tokens() from your Lab A harness.py.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from harness import align, tokens
from transcribers import DIGITS


def cosine(a, b) -> float:
    """Cosine similarity in [-1, 1]. Raises ValueError if either vector is zero."""
    raise NotImplementedError("HINT: embeddings are not unit vectors here.")


def sim_scores(embed, prompts, outputs) -> np.ndarray:
    """One cosine per (prompt, output) pair. `embed` maps audio to a vector; the same embedder
    is used on both sides."""
    raise NotImplementedError("HINT: which two clips belong together?")


def seed_cleanup(text: str) -> str:
    """Lowercase, delete every punctuation character except the apostrophe, single spaces.
    Digits stay digits."""
    raise NotImplementedError("HINT: it is not the Whisper normalizer: 5 and five stay different.")


def number_cleanup(text: str) -> str:
    """seed_cleanup, then every number word of DIGITS becomes its digits."""
    raise NotImplementedError("HINT: build on seed_cleanup.")


def asr_errors(texts, transcripts, cleanup) -> tuple[np.ndarray, np.ndarray]:
    """(errors, reference words) per utterance. The input text is the reference; `cleanup` is
    applied to both sides."""
    raise NotImplementedError("HINT: which side is the reference, the input text or the transcript?")


def paired_difference(p, q) -> tuple[float, float, float]:
    """(mean, low, high) of q - p over paired items: a 95% Student-t interval on the differences."""
    raise NotImplementedError("HINT: take the difference per item first.")


def verdict(interval, higher_is_better: bool) -> str:
    """"P" or "Q" when the interval of q - p excludes 0, else "tie"."""
    raise NotImplementedError("HINT: high SIM is good and high WER is bad.")


def changed_swaps(verdicts: dict) -> list[tuple]:
    """Instrument swaps that reverse a ranking.

    Keys are tuples of instrument names, for example ("weak", "seed"). A swap changes exactly ONE
    element of the key. Return the sorted pairs (key1, key2), key1 < key2, where one verdict is "P"
    and the other is "Q". A tie is not a reversal.
    """
    raise NotImplementedError("HINT: compare keys element by element. How many differ?")
