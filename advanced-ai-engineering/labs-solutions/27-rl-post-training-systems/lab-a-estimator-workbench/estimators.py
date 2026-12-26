"""Advantages, clipped loss, and token weights (Lessons 27.1-27.2). Reference."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClipResult:
    loss: np.ndarray
    grad: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    dual: np.ndarray


def gae(rewards, values, mask, gamma: float, lam: float) -> np.ndarray:
    rewards, values = np.asarray(rewards, float), np.asarray(values, float)
    out = np.zeros_like(rewards)
    for i in range(rewards.shape[0]):
        next_value = next_adv = 0.0
        for t in range(rewards.shape[1] - 1, -1, -1):
            if not mask[i][t]:
                continue
            delta = rewards[i, t] + gamma * next_value - values[i, t]
            next_adv = delta + gamma * lam * next_adv
            next_value = values[i, t]
            out[i, t] = next_adv
    return out


def whiten(adv, mask) -> np.ndarray:
    adv, m = np.asarray(adv, float), np.asarray(mask, bool)
    x = adv[m]
    out = np.zeros_like(adv)
    out[m] = (x - x.mean()) / (x.std(ddof=1) + 1e-8)
    return out


def group_adv(scores, index, eps: float = 1e-6, std_kind: str = "sample") -> np.ndarray:
    scores, index = np.asarray(scores, float), np.asarray(index)
    out = np.empty_like(scores)
    for g in np.unique(index):
        sel = index == g
        x = scores[sel]
        if len(x) == 1:
            mean, std = 0.0, 1.0
        else:
            mean, std = x.mean(), x.std(ddof=1 if std_kind == "sample" else 0)
        out[sel] = x - mean if std_kind == "none" else (x - mean) / (std + eps)
    return out


def loo_adv(scores, index) -> np.ndarray:
    scores, index = np.asarray(scores, float), np.asarray(index)
    out = np.empty_like(scores)
    for g in np.unique(index):
        sel = index == g
        x = scores[sel]
        out[sel] = x - (x.sum() - x) / max(len(x) - 1, 1)
    return out


def clipped_loss(logp, old_logp, adv, eps_l: float, eps_h: float, dual: float | None = 3.0) -> ClipResult:
    logp, old_logp, adv = np.broadcast_arrays(*(np.asarray(x, float) for x in (logp, old_logp, adv)))
    r = np.exp(np.clip(logp - old_logp, -20, 20))
    upper = (adv > 0) & (r > 1 + eps_h)
    lower = (adv < 0) & (r < 1 - eps_l)
    loss = np.maximum(-adv * r, -adv * np.clip(r, 1 - eps_l, 1 + eps_h))
    bound = np.zeros_like(upper)
    if dual is not None:
        bound = (adv < 0) & (loss > -adv * dual)
        loss = np.where(adv < 0, np.minimum(loss, -adv * dual), loss)
    grad = np.where(upper | lower | bound, 0.0, -adv * r)
    return ClipResult(loss, grad, upper, lower, bound)


def token_weights(mask, mode: str, horizon: float | None = None) -> np.ndarray:
    m = np.asarray(mask, float)
    length = m.sum(axis=1, keepdims=True)
    responses = max(int((length > 0).sum()), 1)
    if mode == "token-sum":
        return m
    if mode == "token-mean":
        return m / max(m.sum(), 1.0)
    if mode == "seq-mean-token-sum":
        return m / responses
    if mode == "seq-mean-token-sum-norm":
        return m / responses / horizon
    if mode == "seq-mean-token-mean":
        return m / np.maximum(length, 1.0) / responses
    raise ValueError(f"unknown aggregation mode {mode!r}")
