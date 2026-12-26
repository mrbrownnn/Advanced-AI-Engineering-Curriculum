"""Reference: contrastive loss with its gradient, Margin-MSE, and negative arithmetic."""
from __future__ import annotations

import numpy as np


def info_nce(scores, pos, scale: float, mask=None):
    z = scale * np.asarray(scores, float)
    B = len(z)
    rows = np.arange(B)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask[rows, pos].any():
            raise ValueError("the positive of a query may not be masked")
        z = np.where(mask, -np.inf, z)
    m = z.max(axis=1, keepdims=True)
    log_total = m[:, 0] + np.log(np.exp(z - m).sum(axis=1))
    probs = np.exp(z - log_total[:, None])
    loss = float(np.mean(log_total - z[rows, pos]))
    grad = probs.copy()
    grad[rows, pos] -= 1
    return loss, grad * scale / B, probs


def margin_mse(s_pos, s_neg, t_pos, t_neg):
    s_pos, s_neg, t_pos, t_neg = (np.asarray(x, float) for x in (s_pos, s_neg, t_pos, t_neg))
    e = (s_pos - s_neg) - (t_pos - t_neg)
    g = 2 * e / len(e)
    return float(np.mean(e ** 2)), g, -g


def nominal_negatives(W: int, B: int, n: int, gathered: bool = True) -> dict:
    W = W if gathered else 1
    return {"total": W * B * (1 + n) - 1, "explicit": W * B * n, "other_positives": W * B - 1}


def p_any_false_negative(f: float, n: int) -> float:
    return 1 - (1 - f) ** n
