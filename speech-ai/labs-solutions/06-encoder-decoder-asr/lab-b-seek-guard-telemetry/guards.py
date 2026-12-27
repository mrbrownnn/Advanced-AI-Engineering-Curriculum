"""Reference: guard signals and guard decisions (Lesson 6.6). You write this file.

A threshold of None switches that test off. Compare strictly, as Lesson 6.6 writes it.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Signals:
    ratio: float             # compression ratio of the decoded text
    avg_logprob: float
    no_speech: float         # probability of the nospeech token on the first step


@dataclass(frozen=True)
class Thresholds:
    ratio: float | None = 2.4
    logprob: float | None = -1.0
    no_speech: float | None = 0.6


def compression_ratio(text: str) -> float:
    """UTF-8 bytes over zlib-compressed bytes (default level). Empty text also has a value."""
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data))


def avg_logprob(logprobs: list[float]) -> float:
    """Average token log-probability with the denominator of the reference code."""
    return sum(logprobs) / (len(logprobs) + 1)


def needs_fallback(s: Signals, t: Thresholds) -> bool:
    """Decision 1: should this decode be retried at the next temperature?"""
    return (t.ratio is not None and s.ratio > t.ratio) or \
           (t.logprob is not None and s.avg_logprob < t.logprob)


def silence_guard(s: Signals, t: Thresholds) -> bool:
    """Decision 2: does silence cancel the retry? Needs both the no-speech and logprob thresholds."""
    return t.no_speech is not None and t.logprob is not None and \
        s.no_speech > t.no_speech and s.avg_logprob < t.logprob


def should_skip(s: Signals, t: Thresholds) -> bool:
    """Decision 3: discard the window's text and move on by a full window?

    With t.logprob None there is no log-probability exception.
    """
    if t.no_speech is None or not s.no_speech > t.no_speech:
        return False
    return t.logprob is None or not s.avg_logprob > t.logprob
