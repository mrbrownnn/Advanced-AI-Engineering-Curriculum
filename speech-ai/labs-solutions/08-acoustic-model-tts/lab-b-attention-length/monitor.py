"""What a service can compute from its logs (Lesson 8.2, Incident 08.1)."""
from __future__ import annotations

import math

import numpy as np


def cap_seconds(max_steps, sample_rate=22050, hop=256):
    return max_steps * hop / sample_rate


def missing_frames(seconds, max_steps, sample_rate=22050, hop=256):
    return max(0, math.ceil(seconds * sample_rate / hop) - max_steps)


def attended_positions(alignment, min_frames=2):
    best = np.argmax(alignment, axis=1)
    cuts = np.flatnonzero(np.diff(best)) + 1
    out = []
    for run in np.split(best, cuts):
        if len(run) >= min_frames and (not out or out[-1] != run[0]):
            out.append(int(run[0]))
    return out


def diagonality(alignment, band=0.15):
    n, length = alignment.shape
    i = (np.arange(n) + 0.5) / n
    j = (np.arange(length) + 0.5) / length
    return float((alignment * (np.abs(i[:, None] - j[None, :]) <= band)).sum() / n)


def classify(run, min_coverage=0.95):
    path, length = attended_positions(run.alignment), run.alignment.shape[1]
    if run.capped:
        return "babble" if length - 1 in path else "truncated"
    if len(set(path)) < min_coverage * length:
        return "skip"
    if any(b < a for a, b in zip(path, path[1:])):
        return "repeat"
    return "ok"


def length_band(rates, low=0.01, high=0.99):
    return float(np.quantile(rates, low)), float(np.quantile(rates, high))


def length_alarm(frames, symbols, capped, band):
    return bool(capped or not band[0] <= frames / symbols <= band[1])


def precision_recall(alarms, bad):
    hit = sum(a and b for a, b in zip(alarms, bad))
    return (hit / sum(alarms) if any(alarms) else None, hit / sum(bad) if any(bad) else None)
