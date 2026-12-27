"""Frame arithmetic, chunked encoding, and mismatch by distance to a chunk boundary."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


def crop_frames(seconds, rate):
    return math.floor(Fraction(str(seconds)) * Fraction(str(rate)))


def matched_crop(frames, rate):
    return frames / rate


def frame_index(seconds, sample_rate, hop):
    return round(seconds * sample_rate) // hop


def step_counts(rate, levels, seconds):
    return {"flat": rate * levels * seconds, "frame": rate * seconds}


def chunked_encode(encode, wave, window, hop):
    window = -(-window // hop) * hop
    return np.concatenate([encode(wave[i:i + window]) for i in range(0, len(wave), window)])


def boundary_distance(n_frames, window_frames):
    out = np.full(n_frames, n_frames)
    i = np.arange(n_frames)
    for b in range(window_frames, n_frames, window_frames):
        out = np.minimum(out, np.where(i < b, b - 1 - i, i - b))
    return out


def mismatch_by_distance(whole, chunked, distance, last):
    differs = whole != chunked
    bins = np.minimum(distance, last)
    return np.stack([differs[bins == d].mean(0) if (bins == d).any() else np.full(whole.shape[1], np.nan)
                     for d in range(last + 1)])
