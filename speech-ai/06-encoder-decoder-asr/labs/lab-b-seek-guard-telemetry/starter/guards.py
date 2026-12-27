"""guard signals and guard decisions (Lesson 6.6). You write this file.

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
    raise NotImplementedError("HINT: Bytes, not characters.")


def avg_logprob(logprobs: list[float]) -> float:
    """Average token log-probability with the denominator of the reference code."""
    raise NotImplementedError("HINT: Lesson 6.6: what is added to the token count?")


def needs_fallback(s: Signals, t: Thresholds) -> bool:
    """Decision 1: should this decode be retried at the next temperature?"""
    raise NotImplementedError("HINT: Two independent reasons. Either is enough.")


def silence_guard(s: Signals, t: Thresholds) -> bool:
    """Decision 2: does silence cancel the retry? Needs both the no-speech and logprob thresholds."""
    raise NotImplementedError("HINT: It needs two signals to agree. With one threshold missing it cannot fire.")


def should_skip(s: Signals, t: Thresholds) -> bool:
    """Decision 3: discard the window's text and move on by a full window?

    With t.logprob None there is no log-probability exception.
    """
    raise NotImplementedError("HINT: A confident decode is kept even when the no-speech probability is high.")
