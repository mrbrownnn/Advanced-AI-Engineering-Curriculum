"""Provided. A tiny classifier with one loud input channel. Not part of the exercise.

logits = relu(x @ W1.T) @ W2.T. W1 is random; W2 is fitted by ridge regression.
Input channel LOUD is about 40 times larger than the others, as activation outliers
are in SmoothQuant's problem statement, and W1 is scaled down there to match.
This is synthetic data. It says nothing about a language model's quality.
"""
from __future__ import annotations

import numpy as np

INPUTS, HIDDEN, CLASSES, LOUD = 128, 256, 8, 5


def make_data(n: int, seed: int, shifted: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(x [n, INPUTS] float32, labels [n]). The shifted domain makes channels 10..19
    six times louder; the labels follow the same rule in both domains."""
    centers = np.random.default_rng(100).normal(size=(CLASSES, INPUTS)) * 0.22
    rng = np.random.default_rng(seed)
    y = rng.integers(0, CLASSES, n)
    x = centers[y] + rng.normal(size=(n, INPUTS))
    if shifted:
        x[:, 10:20] *= 6
    x[:, LOUD] *= 40
    return x.astype(np.float32), y


def train(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(W1 [HIDDEN, INPUTS], W2 [CLASSES, HIDDEN]), float32."""
    w1 = np.random.default_rng(seed).normal(size=(HIDDEN, INPUTS)) / np.sqrt(INPUTS)
    w1[:, LOUD] /= 40
    x, y = make_data(6000, seed + 1)
    h = np.maximum(x @ w1.T, 0)
    target = np.eye(CLASSES)[y] - 1 / CLASSES
    w2 = np.linalg.solve(h.T @ h + 10 * np.eye(HIDDEN), h.T @ target).T
    return w1.astype(np.float32), w2.astype(np.float32)
