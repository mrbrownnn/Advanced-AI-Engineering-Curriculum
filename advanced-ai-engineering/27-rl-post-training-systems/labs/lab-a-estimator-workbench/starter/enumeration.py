"""Exact expectation and variance of a gradient estimator. You write this file.

No sampling. Sum over every possible group of responses, weighted by its probability.
Then "unbiased" is an equality you can check, not a guess from a noisy average.
"""
from __future__ import annotations

import numpy as np


def true_gradient(theta, reward: dict) -> np.ndarray:
    """Exact gradient [7, 3] of tiny_policy.objective with respect to theta."""
    raise NotImplementedError("HINT: grad p(y) = p(y) * grad log p(y).")


def estimator_moments(theta, reward: dict, group_size: int, advantage, mode: str) -> tuple[np.ndarray, float]:
    """(mean gradient [7, 3], total variance) of the ascent direction from one group.

    A group is `group_size` independent responses to one prompt. Its direction is the sum
    over tokens of weight * advantage * grad log-probability. Weights come from your
    token_weights(mask, mode). The policy that sampled the group is the policy being
    updated, so every ratio is 1 and no clip acts.

    advantage(members, scores) -> [group_size, MAX_LEN] is given by the caller. `members`
    is a list of Response, `scores` holds their rewards. Entries past the end are ignored.
    Total variance is E|g|^2 - |E g|^2, summed over all entries of theta.
    """
    raise NotImplementedError("HINT: itertools.product over responses. Order matters, repeats are allowed.")


def compare(estimate, truth) -> dict:
    """How the estimate relates to the truth, both flattened.

    scale     the c that minimizes |estimate - c * truth|
    cosine    cosine similarity
    residual  |estimate - scale * truth| / |truth|. Zero means a pure change of step size.
    """
    raise NotImplementedError("HINT: project the estimate on the truth.")
