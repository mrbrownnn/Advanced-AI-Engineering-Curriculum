"""Confidence construction and temperature scaling (Lesson 7.2)."""
from __future__ import annotations

import numpy as np


def softmax(z, T: float = 1.0):
    """Row-wise softmax(z / T) for z of shape (n, K) or (K,). Raise ValueError if T <= 0.

    Must not overflow for logits near 1000.
    """
    raise NotImplementedError("HINT: Subtracting a constant from every logit in a row does not change the softmax. Use that to stay in range.")


def answer_confidence(z, T: float = 1.0):
    """(predicted class per row, softmax probability of that class at temperature T)."""
    p = softmax(z, T)
    pred = p.argmax(axis=-1)
    return pred, p[np.arange(len(p)), pred]


def class_nll(z, labels, T: float) -> float:
    """Mean -ln p_T(true class) in nats. `labels` holds the TRUE class index per row."""
    raise NotImplementedError("HINT: Work with log-probabilities directly; exp followed by log loses very small numbers.")


def fit_temperature(z, labels) -> float:
    """The T in [0.05, 20] that minimizes class_nll. Call it on calibration data only.

    Accurate to about 1%. The loss is smooth with a single minimum in ln T.
    """
    raise NotImplementedError("HINT: A one-dimensional search over ln T is enough. scipy.optimize.minimize_scalar with bounds does it.")


def sequence_logprob(token_logprobs, normalize: bool) -> float:
    """Sum of per-token log-probabilities (nats), or their mean when normalize."""
    raise NotImplementedError('HINT: See the two spellings of "Paris" in Lesson 7.2.')


def split_by_unit(units, fractions: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """Split item indices into named parts so that no unit appears in two parts.

    fractions sum to 1 and apply to the number of distinct units. Shuffle units
    with the seed. Every item lands in exactly one part.
    """
    raise NotImplementedError("HINT: Shuffle and cut the list of distinct units, then send each item where its unit went.")
