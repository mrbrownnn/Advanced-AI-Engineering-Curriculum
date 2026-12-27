"""Word timestamps from CTC posteriors (Lesson 5.7). You write the TODOs.

`log_probs` is (T, K), natural logs. A frame index t covers the time from t to t + 1 frame
durations. Spans are half open: `end` is the first frame after the span.
"""
from __future__ import annotations

from typing import NamedTuple


class Span(NamedTuple):
    token: int
    start: int
    end: int


def forced_align(log_probs, target, blank: int = 0):
    """(path, score): the most probable frame labelling that collapses to `target`.

    path: int array of length T with label ids and `blank`. score: its natural-log probability.
    ValueError when `target` contains `blank`, or when no path exists.
    """
    raise NotImplementedError("HINT: the lattice of Lesson 5.1 with max instead of sum. Remember where each max came from.")


def merge_spans(path, blank: int = 0) -> list[Span]:
    """One Span per emitted label, in order. A label that returns after a blank is a new label."""
    raise NotImplementedError("HINT: '_ _ h h _ i _ _' gives h = frames 2-3 and i = frame 5.")


def group_words(spans, word_starts) -> list[tuple[int, int]]:
    """(first start, last end) in frames of each word.

    word_starts: the set of token ids that begin a word (the tokenizer's boundary marker). Every
    other token continues the word before it. If the first span is no word start, it begins a word anyway.
    """
    raise NotImplementedError("HINT: two spans of one word may have blanks between them. They still belong together.")


def to_seconds(word_frames, hop: float, subsampling: int) -> list[tuple[float, float]]:
    """Frames to seconds. hop is the feature hop in seconds."""
    raise NotImplementedError("HINT: which frame duration do these frames have?")


def spike_words(log_probs, word_starts, blank: int = 0) -> list[tuple[int, int]]:
    """Greedy timestamps: per word, the frame index of its first and of its LAST non-blank argmax frame.

    These are positions, as a decoder reports them, not spans: nothing is added to the last one.
    """
    raise NotImplementedError("HINT: reuse merge_spans and group_words on the argmax path.")


def summarize(errors_by_utterance, tolerance: float, n_boot: int = 500, seed: int = 0) -> dict:
    """Pooled statistics of signed errors in seconds (estimate minus reference; positive = late).

    errors_by_utterance: one sequence of word errors per utterance; empty ones are ignored.
    Keys: "median", "median_ci95" (low, high), "mean", "mae", "within_tolerance" (share with
    |error| <= tolerance), "n_words". The interval is a 95% percentile bootstrap over UTTERANCES.
    """
    raise NotImplementedError("HINT: words of one utterance share noise and speed. What is the independent unit?")


def fit_offset(dev_errors) -> float:
    """The constant (seconds) to ADD to every time so that the median dev error becomes 0."""
    raise NotImplementedError("HINT: watch the sign.")
