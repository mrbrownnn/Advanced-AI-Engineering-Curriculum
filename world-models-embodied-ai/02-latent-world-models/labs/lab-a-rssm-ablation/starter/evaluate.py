"""Open-loop evaluation in shared spaces (Lessons WM2.1-WM2.3). You write this file.

Latents of two models cannot be compared directly. Compare decoded frames, predicted
rewards, or a linear probe of the true state.
"""
from __future__ import annotations

import torch


def open_loop(model, batch, context: int, gen, samples: int = 1):
    """Predict everything after the first `context` frames, without reading those later frames.

    Filter the first `context` frames once, then roll `samples` independent futures per
    sequence with the true actions. No gradients.
    Returns (frames [B, samples, T - context, OBS_DIM], rewards [B, samples, T - context]).
    """
    raise NotImplementedError("HINT: repeat the filtered state per sample, then call imagine once.")


def error_by_horizon(pred: torch.Tensor, target: torch.Tensor, horizons) -> dict:
    """{H: normalized squared error of the H-th predicted step}; H = 1 is the first one.

    pred [B, samples, T, D], target [B, T, D]. Average over sequences, samples and D, then
    divide by the target's variance: per feature over all sequences and steps, averaged
    over features. A value of 1 is as bad as always predicting the mean frame.
    """
    raise NotImplementedError("HINT: error AT step H, not the average up to H.")


def energy_score(samples: torch.Tensor, y: torch.Tensor) -> float:
    """Mean over B of  E|X - y| - 0.5 E|X - X'|  (Euclidean norm; lower is better).

    samples [B, K, D], y [B, D]. X and X' are two DIFFERENT samples of one row, so average
    over the K * (K - 1) ordered pairs. With K = 1 the second term is 0.
    Unlike squared error, this score is best when the samples follow the true distribution.
    """
    raise NotImplementedError("HINT: check it on a fair coin: perfect sampling must beat the average.")


def linear_probe_r2(train_x, train_y, test_x, test_y) -> float:
    """Fit y = w x + b by least squares on train, return R^2 on test (1 = perfect, 0 = the test mean).

    x [N, D], y [N]. Some columns may be constant or redundant: add a small ridge (1e-3).
    """
    raise NotImplementedError("HINT: normal equations with a column of ones; float64 helps.")
