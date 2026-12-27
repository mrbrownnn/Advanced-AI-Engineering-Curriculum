"""put a transcript error next to the window that made it. You write this file.

Times are seconds in the original file. A segment is (start, end, [words]).
"""
from __future__ import annotations

from collections import Counter


def silent_insertions(segments, speech: list[tuple[float, float]]) -> int:
    """Words in segments that overlap no reference speech span at all.

    Touching at an end point is not an overlap. A segment that overlaps some speech counts
    nothing here, even when part of its text is invented: this is a lower bound.
    """
    raise NotImplementedError("HINT: Overall WER hides these. Compare time spans, not words.")


def recovered_words(utterance, segments) -> int:
    """Reference words of one utterance (start, end, [words]) found in overlapping segments.

    Count each word at most as often as it occurs on both sides.
    """
    raise NotImplementedError("HINT: This is a multiset intersection.")


def words_in(span: tuple[float, float], utterances) -> int:
    """Reference words of utterances whose midpoint lies in [span start, span end)."""
    raise NotImplementedError("HINT: Use it on the audio that a skipped window threw away.")


def insertion_rate_by_no_speech(windows: list[tuple[float, int]], threshold: float) -> dict:
    """windows holds (no-speech probability, silent insertions) per window.

    Return {"high": (windows, insertions, insertions per window), "low": (...)} where high
    means probability > threshold. An empty group has rate 0.0.
    """
    raise NotImplementedError("HINT: A count alone cannot show concentration: the groups differ in size.")
