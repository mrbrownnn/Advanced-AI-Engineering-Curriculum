"""Noise schedules and closed-form noising (Lesson GM2.1). You write this file.

Arrays are indexed 0..T-1. Index i holds the README's step t = i + 1. So abar[0] is the
README's alpha-bar at t = 1, and it is not 1. add_noise and snr must work for numpy
arrays, torch tensors and plain floats: use + - * / ** only.
"""
from __future__ import annotations

import numpy as np


def linear_betas(T: int = 1000, first: float = 1e-4, last: float = 0.02) -> np.ndarray:
    """[T] noise variances, evenly spaced, both ends included."""
    raise NotImplementedError("HINT: the README check in section 06 builds the same list.")


def cosine_betas(T: int = 1000, s: float = 0.008, max_beta: float = 0.999) -> np.ndarray:
    """[T] noise variances of the cosine schedule, each clipped to at most max_beta."""
    raise NotImplementedError("HINT: f needs T + 1 values, t = 0..T, to give T ratios.")


def alpha_bar(betas) -> np.ndarray:
    """[T] cumulative signal fractions."""
    raise NotImplementedError("HINT: a sum or a product? Check that alpha_bar[0] == 1 - betas[0].")


def snr(abar):
    """Signal-to-noise ratio for abar < 1."""
    raise NotImplementedError("HINT: signal variance over noise variance.")


def add_noise(x0, eps, abar):
    """x_t from a clean sample and noise. abar is a number or broadcasts against x0."""
    raise NotImplementedError("HINT: abar is a variance fraction. What multiplies an amplitude?")
