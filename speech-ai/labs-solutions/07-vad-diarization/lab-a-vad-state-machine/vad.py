"""Reference: frames in, segments out (Lessons 7.1 and 7.2)."""
from __future__ import annotations

import math

import numpy as np


def energy_db(x, frame, hop, eps=1e-10):
    x = np.asarray(x, float)
    if len(x) < frame:
        return np.empty(0)
    power = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop] ** 2
    return 10 * np.log10(power.mean(axis=1) + eps)


def energy_scores(energy, quantile=0.1):
    return np.asarray(energy) - np.quantile(energy, quantile)


def silence_frames(min_silence_ms, window, sr):
    return math.ceil(sr * min_silence_ms / 1000 / window)


def speech_frames(min_speech_ms, window, sr):
    return math.floor(sr * min_speech_ms / 1000 / window) + 1


def segments(probs, *, threshold=0.5, neg_threshold=None, window=512, sr=16000,
             min_speech_ms=250, min_silence_ms=100, pad_ms=30):
    low = max(threshold - 0.15, 0.01) if neg_threshold is None else neg_threshold
    min_silence, min_speech = sr * min_silence_ms / 1000, sr * min_speech_ms / 1000
    total, start, tentative, kept = len(probs) * window, None, None, []
    for i, p in enumerate(probs):
        at = i * window
        if p >= threshold:
            tentative = None
            if start is None:
                start = at
        elif p < low and start is not None:
            if tentative is None:
                tentative = at
            if at - tentative >= min_silence:
                if tentative - start > min_speech:
                    kept.append((start, tentative))
                start = tentative = None
    if start is not None and total - start > min_speech:
        kept.append((start, total))

    pad, out = int(sr * pad_ms / 1000), []
    for i, (a, b) in enumerate(kept):
        before = a if i == 0 else a - kept[i - 1][1]
        after = total - b if i == len(kept) - 1 else kept[i + 1][0] - b
        left = min(pad, before) if i == 0 or before >= 2 * pad else before // 2
        right = min(pad, after) if i == len(kept) - 1 or after >= 2 * pad else after // 2
        out.append((a - left, b + right))
    return out


def make_windows(x, hop, mode, native=512):
    x = np.asarray(x, float)
    if mode == "native":
        n = len(x) // native
        return x[: n * native].reshape(n, native)
    if mode not in ("padded", "rechunked") or hop > native:
        raise ValueError(f"mode {mode!r} with hop {hop}")
    n = len(x) // hop
    if mode == "padded":
        return np.pad(x[: n * hop].reshape(n, hop), ((0, 0), (0, native - hop)))
    x = np.concatenate([np.zeros(native - hop), x[: n * hop]])
    return x[np.arange(n)[:, None] * hop + np.arange(native)]


def to_frames(probs, window, hop, n_frames):
    centre = np.arange(n_frames) * hop + hop // 2
    return np.asarray(probs)[np.minimum(centre // window, len(probs) - 1)]
