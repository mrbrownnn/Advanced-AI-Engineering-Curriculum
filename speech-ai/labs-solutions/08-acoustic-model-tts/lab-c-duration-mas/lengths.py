"""Three pinned rules from predicted log-durations to frames (Lessons 8.3-8.5)."""
from __future__ import annotations

import numpy as np


def fs2_frames(log_d, control=1.0):
    rounded = np.round(np.exp(np.asarray(log_d, float)) - 1) * control
    return np.maximum(rounded, 0).astype(int)


def vits_frames(log_w, scale=1.0):
    return np.ceil(np.exp(np.asarray(log_w, float)) * scale).astype(int)


def matcha_frames(log_w, scale=1.0):
    scaled = np.ceil(np.exp(np.asarray(log_w, float))) * scale
    ends = np.round(np.cumsum(scaled), 9)
    total = max(1, int(ends[-1]))
    covered = np.minimum(np.ceil(ends).astype(int), total)
    return np.diff(covered, prepend=0)


def achieved_ratio(rule, sentences, control):
    return sum(rule(s, control).sum() for s in sentences) / sum(rule(s, 1.0).sum() for s in sentences)


def zero_share(rule, sentences, control):
    counts = np.concatenate([rule(s, control) for s in sentences])
    return float((counts == 0).mean())
