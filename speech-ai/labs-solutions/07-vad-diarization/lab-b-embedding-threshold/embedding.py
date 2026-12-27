"""Reference: pooling, the margin loss, and scores (Lesson 7.3)."""
from __future__ import annotations

import numpy as np
import torch


def stats_pool(x):
    mean = x.mean(dim=1)
    var = ((x - mean[:, None]) ** 2).mean(dim=1)
    return torch.cat([mean, torch.sqrt(var + 1e-6)], dim=1)


def aam_logits(cos, y, margin=0.2, scale=30.0):
    theta = torch.arccos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
    target = torch.nn.functional.one_hot(y, cos.shape[1])
    return scale * torch.cos(theta + margin * target)


def cos_to_distance(cos):
    return np.sqrt(np.maximum(0.0, 2 - 2 * np.asarray(cos, float)))


def distance_to_cos(d):
    return 1 - np.asarray(d, float) ** 2 / 2


def eer(same, different):
    same, different = np.sort(same), np.sort(different)
    t = np.unique(np.concatenate([same, different]))
    reject = np.searchsorted(same, t, "left") / len(same)
    accept = 1 - np.searchsorted(different, t, "left") / len(different)
    i = int(np.argmin(np.abs(accept - reject)))
    return float((accept[i] + reject[i]) / 2)
