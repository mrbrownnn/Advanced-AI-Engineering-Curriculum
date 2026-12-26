"""Exact expectation and variance of a gradient estimator. Reference."""
from __future__ import annotations

import itertools

import numpy as np

from estimators import token_weights
from tiny_policy import MAX_LEN, all_responses, grad_logp, prob


def true_gradient(theta, reward: dict) -> np.ndarray:
    return sum(prob(theta, y) * reward[y.tokens] * grad_logp(theta, y).sum(axis=0) for y in all_responses())


def estimator_moments(theta, reward: dict, group_size: int, advantage, mode: str) -> tuple[np.ndarray, float]:
    ys = all_responses()
    probs = [prob(theta, y) for y in ys]
    scores = [grad_logp(theta, y) for y in ys]
    mean, second = np.zeros(np.shape(theta)), 0.0
    for group in itertools.product(range(len(ys)), repeat=group_size):
        members = [ys[i] for i in group]
        mask = np.zeros((group_size, MAX_LEN))
        for row, y in enumerate(members):
            mask[row, :len(y.tokens)] = 1
        w = token_weights(mask, mode)
        adv = advantage(members, np.array([reward[y.tokens] for y in members], float))
        g = sum(np.tensordot(w[row, :len(y.tokens)] * adv[row, :len(y.tokens)], scores[i], axes=1)
                for row, (i, y) in enumerate(zip(group, members)))
        p = np.prod([probs[i] for i in group])
        mean += p * g
        second += p * float((g * g).sum())
    return mean, second - float((mean * mean).sum())


def compare(estimate, truth) -> dict:
    dot, nt = float((estimate * truth).sum()), float((truth * truth).sum())
    scale = dot / nt
    return {"cosine": dot / float(np.linalg.norm(estimate)) / nt ** 0.5, "scale": scale,
            "residual": float(np.linalg.norm(estimate - scale * truth)) / nt ** 0.5}
