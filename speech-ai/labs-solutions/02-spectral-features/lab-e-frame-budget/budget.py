"""Reference: sequence budget and SpecAugment in frontend units (Lesson 2.7)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Policy:
    F: int
    m_F: int
    T: int
    p: float
    m_T: int


LB = Policy(F=27, m_F=1, T=100, p=1.0, m_T=1)
SM = Policy(F=15, m_F=2, T=70, p=0.2, m_T=2)


def frames(seconds, hop, sr=16_000):
    return round(seconds * sr) // hop


def positions(n_frames, stride):
    return -(-n_frames // stride)


def samples_per_position(hop, stride):
    return hop * stride


def attention_ratio(n_new, n_old):
    return (n_new / n_old) ** 2


def rederive(policy, old_hop, old_mels, new_hop, new_mels):
    return replace(policy, F=round(policy.F * new_mels / old_mels), T=round(policy.T * old_hop / new_hop))


def longest_time_mask(policy, n_frames):
    return min(policy.T, int(policy.p * n_frames))


def draw_masks(policy, n_mels, n_frames, rng):
    out = []
    for axis, count, widest, size in (("mel", policy.m_F, min(policy.F, n_mels), n_mels),
                                      ("time", policy.m_T, longest_time_mask(policy, n_frames), n_frames)):
        for _ in range(count):
            width = int(rng.integers(0, widest + 1))
            out.append((axis, int(rng.integers(0, max(1, size - width))), width))
    return out


def apply_masks(feats, masks, fill="mean"):
    out = feats.copy()
    value = float(feats.mean()) if fill == "mean" else float(fill)
    for axis, start, width in masks:
        if axis == "mel":
            out[start:start + width] = value
        else:
            out[:, start:start + width] = value
    return out


def masked_fraction(masks, axis, size):
    hit = np.zeros(size, bool)
    for name, start, width in masks:
        if name == axis:
            hit[start:start + width] = True
    return float(hit.mean())
