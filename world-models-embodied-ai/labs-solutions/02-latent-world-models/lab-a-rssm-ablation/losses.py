"""Reference: KL terms and value transforms (Lesson WM2.3)."""
from __future__ import annotations

import torch


def categorical_kl(q, p):
    return (q * (q.log() - p.log())).sum((-1, -2))


def kl_losses(post, prior, free_nats=1.0):
    dyn = categorical_kl(post.detach(), prior).clamp(min=free_nats)
    rep = categorical_kl(post, prior.detach()).clamp(min=free_nats)
    return dyn.mean(), rep.mean()


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def two_hot(y, bins):
    y = y.clamp(bins[0], bins[-1])
    hi = torch.searchsorted(bins, y, right=True).clamp(1, len(bins) - 1)
    lo = hi - 1
    w_hi = (y - bins[lo]) / (bins[hi] - bins[lo])
    out = torch.zeros(*y.shape, len(bins), dtype=bins.dtype)
    out.scatter_(-1, lo[..., None], (1 - w_hi)[..., None])
    out.scatter_(-1, hi[..., None], w_hi[..., None])
    return out
