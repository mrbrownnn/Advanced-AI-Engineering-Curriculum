"""Word timestamps from CTC posteriors (Lesson 5.7)."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Span(NamedTuple):
    token: int
    start: int
    end: int


def forced_align(log_probs, target, blank: int = 0) -> tuple[np.ndarray, float]:
    log_probs = np.asarray(log_probs, dtype=float)
    target = [int(c) for c in target]
    if blank in target:
        raise ValueError(f"target contains the blank index {blank}")
    if len(log_probs) < len(target) + sum(a == b for a, b in zip(target, target[1:])):
        raise ValueError("no path: too few frames")
    ext = np.array([blank] + [x for c in target for x in (c, blank)])
    skip = np.zeros(len(ext), dtype=bool)
    skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    score = np.full(len(ext), -np.inf)
    score[:2] = log_probs[0, ext[:2]]
    back = np.zeros((len(log_probs), len(ext)), dtype=int)
    for t in range(1, len(log_probs)):
        options = np.full((3, len(ext)), -np.inf)
        options[0] = score
        options[1, 1:] = score[:-1]
        options[2, 2:] = np.where(skip[2:], score[:-2], -np.inf)
        back[t] = options.argmax(0)
        score = options.max(0) + log_probs[t, ext]
    s = len(ext) - 1
    if len(ext) > 1 and score[-2] > score[-1]:
        s -= 1
    total = float(score[s])
    states = [s]
    for t in range(len(log_probs) - 1, 0, -1):
        s -= back[t, s]
        states.append(s)
    return ext[states[::-1]], total


def merge_spans(path, blank: int = 0) -> list[Span]:
    out: list[Span] = []
    for t, c in enumerate(path):
        if c == blank:
            continue
        if t and path[t - 1] == c:
            out[-1] = out[-1]._replace(end=t + 1)
        else:
            out.append(Span(int(c), t, t + 1))
    return out


def group_words(spans, word_starts) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s in spans:
        if s.token in word_starts or not out:
            out.append((s.start, s.end))
        else:
            out[-1] = (out[-1][0], s.end)
    return out


def to_seconds(word_frames, hop: float, subsampling: int) -> list[tuple[float, float]]:
    d = hop * subsampling
    return [(a * d, b * d) for a, b in word_frames]


def spike_words(log_probs, word_starts, blank: int = 0) -> list[tuple[int, int]]:
    return [(a, b - 1) for a, b in group_words(merge_spans(np.argmax(log_probs, 1), blank), word_starts)]


def summarize(errors_by_utterance, tolerance: float, n_boot: int = 500, seed: int = 0) -> dict:
    groups = [np.asarray(e, dtype=float) for e in errors_by_utterance if len(e)]
    e = np.concatenate(groups)
    rng = np.random.default_rng(seed)
    draws = [np.median(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n_boot)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"median": float(np.median(e)), "median_ci95": (float(low), float(high)), "mean": float(e.mean()),
            "mae": float(np.abs(e).mean()), "within_tolerance": float((np.abs(e) <= tolerance).mean()), "n_words": len(e)}


def fit_offset(dev_errors) -> float:
    return -float(np.median(dev_errors))
