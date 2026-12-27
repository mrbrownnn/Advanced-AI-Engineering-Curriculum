"""Reference: three mitigations at three layers (Lesson 6.7). You write this file.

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
    on = np.r_[False, level_db >= onset_db, False].astype(int)
    starts, ends = np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)
    pad = round(hangover_s / HOP_S)
    frames: list[list[int]] = []
    for a, b in zip(starts, ends):
        if b - a < round(min_speech_s / HOP_S):
            continue
        a, b = max(0, int(a) - pad), min(len(level_db), int(b) + pad)
        if frames and a <= frames[-1][1]:
            frames[-1][1] = b
        else:
            frames.append([a, b])
    return [(a * HOP_S, b * HOP_S) for a, b in frames]


def drop_isolated(emissions: list, clip_s: float, threshold_s: float, min_prob: float) -> list:
    """Decoding layer. A toy version of `hallucination_silence_threshold`.

    Drop an emission when it is suspicious (prob < min_prob) AND isolated: the gap to the
    previous emission (or the clip start) and the gap to the next one (or the clip end) are
    both >= threshold_s. Gaps are measured in the original list, before anything is dropped.
    The real anomaly score uses other signals: read `timing.py` at the pinned commit.
    """
    ends = [0.0] + [e.end for e in emissions]
    starts = [e.start for e in emissions] + [clip_s]
    return [e for i, e in enumerate(emissions)
            if not (e.prob < min_prob and e.start - ends[i] >= threshold_s and starts[i + 1] - e.end >= threshold_s)]


def build_bag(texts: list[str], min_count: int = 2) -> list[str]:
    """Output layer, step 1. Whole outputs seen at least min_count times on non-speech clips.

    Most frequent first, ties in alphabetical order. Empty outputs do not count. Build it on
    clips that you do not use for scoring.
    """
    c = Counter(t for t in texts if t.strip())
    return [t for t, n in sorted(c.items(), key=lambda x: (-x[1], x[0])) if n >= min_count]


def bag_filter(text: str, bag: list[str]) -> str:
    """Output layer, step 2. Empty string when the whole output is in the bag; else unchanged."""
    return "" if text in bag else text
