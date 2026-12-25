"""Confidence construction and temperature scaling (Lesson 7.2)."""
from __future__ import annotations

import numpy as np


def softmax(z, T: float = 1.0):
    """Row-wise softmax(z / T) for z of shape (n, K) or (K,). Raise ValueError if T <= 0.

    Must not overflow for logits near 1000.
    """
    if T <= 0:
        raise ValueError("temperature must be positive")
    v = np.asarray(z, float) / T
    e = np.exp(v - v.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def answer_confidence(z, T: float = 1.0):
    """(predicted class per row, softmax probability of that class at temperature T)."""
    p = softmax(z, T)
    pred = p.argmax(axis=-1)
    return pred, p[np.arange(len(p)), pred]


def class_nll(z, labels, T: float) -> float:
    """Mean -ln p_T(true class) in nats. `labels` holds the TRUE class index per row."""
    v = np.asarray(z, float) / T
    v = v - v.max(axis=1, keepdims=True)
    logp = v - np.log(np.exp(v).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(v)), np.asarray(labels)].mean())


def fit_temperature(z, labels) -> float:
    """The T in [0.05, 20] that minimizes class_nll. Call it on calibration data only.

    Accurate to about 1%. The loss is smooth with a single minimum in ln T.
    """
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda t: class_nll(z, labels, float(np.exp(t))),
                          bounds=(np.log(0.05), np.log(20)), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(res.x))


def sequence_logprob(token_logprobs, normalize: bool) -> float:
    """Sum of per-token log-probabilities (nats), or their mean when normalize."""
    s = float(np.sum(token_logprobs))
    return s / len(token_logprobs) if normalize else s


def split_by_unit(units, fractions: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """Split item indices into named parts so that no unit appears in two parts.

    fractions sum to 1 and apply to the number of distinct units. Shuffle units
    with the seed. Every item lands in exactly one part.
    """
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    units = np.asarray(units)
    ids = np.random.default_rng(seed).permutation(np.unique(units))
    cuts = np.round(np.cumsum(list(fractions.values()))[:-1] * len(ids)).astype(int)
    return {name: np.flatnonzero(np.isin(units, part))
            for name, part in zip(fractions, np.split(ids, cuts))}
