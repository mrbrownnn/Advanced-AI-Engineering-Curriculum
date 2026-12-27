"""Reference: the training loss and its split by noise level (Lesson GM2.2)."""
from __future__ import annotations

import numpy as np

from schedules import add_noise
from targets import make_target


def denoising_loss(net, x0, t, eps, abar, kind: str):
    level = abar[t][:, None]
    pred = net(add_noise(x0, eps, level), t)
    return ((pred - make_target(kind, x0, eps, level)) ** 2).mean(dim=1)


def bucket_means(t, loss, T: int, buckets: int = 10) -> np.ndarray:
    which = np.asarray(t) * buckets // T
    loss = np.asarray(loss)
    return np.array([loss[which == b].mean() if (which == b).any() else np.nan for b in range(buckets)])
