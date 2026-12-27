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
    raise NotImplementedError("HINT: Lesson 3.6, first formula.")


def combine(states, w):
    """Weighted sum over layers: (layers, ..., width) and (layers,) give (..., width)."""
    raise NotImplementedError("HINT: normalize w first, then sum over axis 0 only.")


def fit_scaler(states):
    """(mean, std) per layer and feature over all utterances and frames, shape (layers, 1, 1, width).

    Fit it on training states only and use the same numbers for the test states. The std is
    at least 1e-5, so a constant feature does not divide by zero.
    """
    raise NotImplementedError("HINT: if one layer has large values, a small weight on it still dominates the sum. Statistics must not mix layers.")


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
        raise NotImplementedError("HINT: pool over frames, not over utterances, and only for the utterance-level task.")


def collapse(labels) -> list[int]:
    """Frame labels to a phone sequence: every run of equal labels becomes one symbol."""
    raise NotImplementedError("HINT: keep a label when it differs from the one before it.")


def edit_distance(ref, hyp) -> int:
    """Smallest number of substitutions, deletions and insertions that turns ref into hyp."""
    raise NotImplementedError("HINT: fill a table row by row. The first row and column count pure insertions and deletions.")


def error_rate(refs, hyps) -> float:
    """Corpus error rate: all edits divided by all reference symbols. It can exceed 1."""
    raise NotImplementedError("HINT: a mean of per-utterance rates gives short utterances too much influence.")


def paired_interval(a, b, confidence: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high) of a - b with a Student t interval over pairs. a[i], b[i] share seed i.

    Raise ValueError for fewer than 2 pairs or unequal lengths.
    """
    raise NotImplementedError("HINT: take the differences first, then treat them as one sample with n - 1 degrees of freedom.")
