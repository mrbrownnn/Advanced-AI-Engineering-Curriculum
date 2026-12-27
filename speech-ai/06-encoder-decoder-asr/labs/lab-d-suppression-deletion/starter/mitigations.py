"""three mitigations at three layers (Lesson 6.7). You write this file.

An Emission has text, start and end in seconds, and prob in 0..1.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

HOP_S = 0.01


def vad_spans(level_db: np.ndarray, onset_db: float, min_speech_s: float = 0.1,
              hangover_s: float = 0.2) -> list[tuple[float, float]]:
    """Input layer. Energy VAD: (start, end) in seconds of regions to keep.

    level_db holds one level per 10 ms frame. A run is a maximal block of consecutive
    frames with level >= onset_db. Drop runs shorter than min_speech_s. Then extend each
    run by hangover_s on both sides, clip to the audio, and merge spans that touch or overlap.
    """
    raise NotImplementedError("HINT: Order matters: drop short runs first, then extend, then merge.")


def drop_isolated(emissions: list, clip_s: float, threshold_s: float, min_prob: float) -> list:
    """Decoding layer. A toy version of `hallucination_silence_threshold`.

    Drop an emission when it is suspicious (prob < min_prob) AND isolated: the gap to the
    previous emission (or the clip start) and the gap to the next one (or the clip end) are
    both >= threshold_s. Gaps are measured in the original list, before anything is dropped.
    The real anomaly score uses other signals: read `timing.py` at the pinned commit.
    """
    raise NotImplementedError("HINT: Judge every emission against the original neighbours.")


def build_bag(texts: list[str], min_count: int = 2) -> list[str]:
    """Output layer, step 1. Whole outputs seen at least min_count times on non-speech clips.

    Most frequent first, ties in alphabetical order. Empty outputs do not count. Build it on
    clips that you do not use for scoring.
    """
    raise NotImplementedError("HINT: Count complete outputs, not single words.")


def bag_filter(text: str, bag: list[str]) -> str:
    """Output layer, step 2. Empty string when the whole output is in the bag; else unchanged."""
    raise NotImplementedError("HINT: A phrase inside a longer sentence is not a match.")
