"""KL terms and value transforms (Lesson WM2.3). You write this file.

Probability tensors have shape [..., variables, classes]. Every entry is > 0, because the
model mixes in 1% uniform. All KL values are in nats.
"""
from __future__ import annotations

import torch


def categorical_kl(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """KL(q || p) summed over the independent variables. Shape [...]."""
    raise NotImplementedError("HINT: Lesson WM2.2 worked example, then add up the variables.")


def kl_losses(post: torch.Tensor, prior: torch.Tensor, free_nats: float = 1.0):
    """Return scalar (dyn, rep), without the beta weights.

    dyn trains only the prior, rep trains only the posterior. Free bits act on the KL of
    each batch element and time step, summed over variables. Then take the mean.
    free_nats = 0 means no free bits. Below the threshold there must be no gradient.
    """
    raise NotImplementedError("HINT: same number twice, but which side is a constant in each?")


def symlog(x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("HINT: it must be odd: symlog(-x) = -symlog(x).")


def symexp(x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("HINT: the inverse of symlog.")


def two_hot(y: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Targets y [...] to weights [..., len(bins)] on the two neighbouring bins.

    bins is sorted and its spacing may be uneven. The weighted mean of the bins equals y.
    A y outside the bins puts all its weight on the nearest end bin.
    """
    raise NotImplementedError("HINT: the closer bin gets the larger weight. torch.searchsorted finds the pair.")
