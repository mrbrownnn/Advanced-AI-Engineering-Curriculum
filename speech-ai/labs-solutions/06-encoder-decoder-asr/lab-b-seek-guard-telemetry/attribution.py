"""Reference: put a transcript error next to the window that made it. You write this file.

Times are seconds in the original file. A segment is (start, end, [words]).
"""
from __future__ import annotations

from collections import Counter


def silent_insertions(segments, speech: list[tuple[float, float]]) -> int:
    """Words in segments that overlap no reference speech span at all.

    Touching at an end point is not an overlap. A segment that overlaps some speech counts
    nothing here, even when part of its text is invented: this is a lower bound.
    """
    return sum(len(words) for a, b, words in segments
               if not any(a < e and s < b for s, e in speech))


def recovered_words(utterance, segments) -> int:
    """Reference words of one utterance (start, end, [words]) found in overlapping segments.

    Count each word at most as often as it occurs on both sides.
    """
    start, end, words = utterance
    heard = Counter(w for a, b, ws in segments if a < end and start < b for w in ws)
    return sum((Counter(words) & heard).values())


def words_in(span: tuple[float, float], utterances) -> int:
    """Reference words of utterances whose midpoint lies in [span start, span end)."""
    return sum(len(w) for a, b, w in utterances if span[0] <= (a + b) / 2 < span[1])


def insertion_rate_by_no_speech(windows: list[tuple[float, int]], threshold: float) -> dict:
    """windows holds (no-speech probability, silent insertions) per window.

    Return {"high": (windows, insertions, insertions per window), "low": (...)} where high
    means probability > threshold. An empty group has rate 0.0.
    """
    out = {}
    for name, group in (("high", [n for p, n in windows if p > threshold]),
                        ("low", [n for p, n in windows if not p > threshold])):
        out[name] = (len(group), sum(group), sum(group) / len(group) if group else 0.0)
    return out
