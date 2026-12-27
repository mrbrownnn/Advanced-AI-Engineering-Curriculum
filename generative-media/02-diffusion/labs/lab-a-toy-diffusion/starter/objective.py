"""The training loss and its split by noise level (Lesson GM2.2). You write this file."""
from __future__ import annotations

import numpy as np

from schedules import add_noise
from targets import make_target


def denoising_loss(net, x0, t, eps, abar, kind: str):
    """Per-example loss, a torch tensor [B].

    net    callable net(x_t, t) -> [B, 2]
    x0     [B, 2] clean samples;  eps [B, 2] standard normal noise
    t      [B] integer indices into abar, a different one for each example
    abar   [T] tensor
    The loss is the squared error against the target of `kind`, averaged over the two
    coordinates. Do not average over the batch: the caller needs one value per example.
    """
    raise NotImplementedError("HINT: abar[t] has shape [B]. Which shape do you need beside [B, 2]?")


def bucket_means(t, loss, T: int, buckets: int = 10) -> np.ndarray:
    """Mean loss for each of `buckets` equal ranges of t in 0..T-1; nan for an empty range."""
    raise NotImplementedError("HINT: integer arithmetic maps t to its bucket number.")
