"""Weighted-sum probe and its metrics (Lesson 3.6). You write this file.

`states` always has the layer on axis 0: (layers, utterances, frames, width). Layer 0 is the
state before the Transformer. A single-layer probe is the same probe on states[l:l+1].
"""
from __future__ import annotations

import math

import torch
from scipy import stats
from torch import nn


def layer_weights(w):
    """Softmax weights pi of the raw scalars w. They sum to 1."""
    return torch.softmax(w, 0)


def combine(states, w):
    """Weighted sum over layers: (layers, ..., width) and (layers,) give (..., width)."""
    return torch.einsum("l,l...->...", layer_weights(w), states)


def fit_scaler(states):
    """(mean, std) per layer and feature over all utterances and frames, shape (layers, 1, 1, width).

    Fit it on training states only and use the same numbers for the test states. The std is
    at least 1e-5, so a constant feature does not divide by zero.
    """
    return states.mean((1, 2), keepdim=True), states.std((1, 2), keepdim=True).clamp_min(1e-5)


class WeightedProbe(nn.Module):
    """combine(states, self.w) -> optional mean over frames -> one linear layer.

    self.w starts at zero, so training starts from the plain average of the layers.
    self.linear is the only other parameter group. With pool=False the output is
    (utterances, frames, classes); with pool=True it is (utterances, classes).
    """

    def __init__(self, layers: int, width: int, classes: int, pool: bool):
        super().__init__()
        self.pool = pool
        self.w = nn.Parameter(torch.zeros(layers))
        self.linear = nn.Linear(width, classes)

    def forward(self, states):
        h = combine(states, self.w)
        return self.linear(h.mean(1) if self.pool else h)


def collapse(labels) -> list[int]:
    """Frame labels to a phone sequence: every run of equal labels becomes one symbol."""
    labels = [int(v) for v in labels]
    return [v for i, v in enumerate(labels) if i == 0 or v != labels[i - 1]]


def edit_distance(ref, hyp) -> int:
    """Smallest number of substitutions, deletions and insertions that turns ref into hyp."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (r != h))
    return row[-1]


def error_rate(refs, hyps) -> float:
    """Corpus error rate: all edits divided by all reference symbols. It can exceed 1."""
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps, strict=True)) / sum(len(r) for r in refs)


def paired_interval(a, b, confidence: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of a - b with a Student t interval over pairs. a[i], b[i] share seed i.

    Raise ValueError for fewer than 2 pairs or unequal lengths.
    """
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("need at least two complete pairs")
    d = [x - y for x, y in zip(a, b)]
    n, mean = len(d), sum(d) / len(d)
    se = math.sqrt(sum((v - mean) ** 2 for v in d) / (n - 1) / n)
    half = float(stats.t.ppf((1 + confidence) / 2, n - 1)) * se
    return mean, mean - half, mean + half
