"""Compare what the model promises with what the environment pays (Lesson WM2.4). You write this file."""
from __future__ import annotations

import torch

from arena import EPISODE


def matched_returns(model, env, policy, start, length: int = EPISODE):
    """Undiscounted return of the same policy from the same start states, twice.

    Returns (imagined [M, B], real [M, B], imagined rollout, real rollout). Actions are the
    most likely ones (gen=None), so the two differ only because model and environment differ.
    The policy acts on imagined states in the model and on real states in the environment.
    """
    raise NotImplementedError("HINT: two calls of rollout. What must be equal in both?")


def replay(model, start, actions) -> torch.Tensor:
    """Rewards [T, M, B] the model predicts when it is fed recorded actions [T, M, B] from
    the recorded start. The model uses its own predicted states after the start. No gradients."""
    raise NotImplementedError("HINT: open loop. No policy is involved.")


def first_divergence(predicted, real, tolerance: float) -> torch.Tensor:
    """First step index t with |predicted[t] - real[t]| > tolerance, per episode: [M, B] integers.
    An episode that never diverges gets T, the number of steps."""
    raise NotImplementedError("HINT: argmax of an all-false column is 0, which is not `never`.")


def visit_fraction(states, low, high) -> torch.Tensor:
    """Share of steps that end inside the box low <= state <= high, per member: [M].

    states [T + 1, M, B, 2]; the start state was not chosen by the policy, so leave it out.
    low, high are pairs of numbers.
    """
    raise NotImplementedError("HINT: inside means inside on both axes.")
