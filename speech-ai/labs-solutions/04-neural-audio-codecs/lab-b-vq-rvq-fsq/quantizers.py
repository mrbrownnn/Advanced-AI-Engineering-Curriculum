"""VQ, RVQ and FSQ on batches of latents. All tensors are torch.

Shapes: z [N, d], one codebook [K, d], books = list of Q codebooks, codes [N, Q] (int64).
"""
from __future__ import annotations

import math

import torch


def nearest(z, book):
    return ((z * z).sum(1, keepdim=True) - 2 * z @ book.T + (book * book).sum(1)).argmin(1)


def straight_through(z, q):
    return z + (q - z).detach()


def usage(idx, size):
    p = torch.bincount(idx.reshape(-1), minlength=size).double()
    p = p / p.sum()
    q = p[p > 0]
    h = float(-(q * q.log2()).sum())
    return {"entropy_bits": h, "perplexity": 2 ** h, "used": int(len(q)), "dead": int(size - len(q))}


@torch.no_grad()
def ema_step(state, z, idx, decay, dead_below, rng):
    count, total, book = state["count"], state["total"], state["book"]
    size = len(count)
    batch_total = torch.zeros_like(total).index_add_(0, idx, z)
    count.mul_(decay).add_(torch.bincount(idx, minlength=size).to(count), alpha=1 - decay)
    total.mul_(decay).add_(batch_total, alpha=1 - decay)
    seen = count > 0
    book[seen] = total[seen] / count[seen, None]
    dead = count < dead_below
    n = int(dead.sum())
    if n:
        book[dead] = z[torch.randint(len(z), (n,), generator=rng)]
        count[dead] = max(dead_below, 1.0)
        total[dead] = book[dead] * max(dead_below, 1.0)
    return n


def rvq_encode(z, books):
    residual, codes = z, []
    for book in books:
        k = nearest(residual, book)
        residual = residual - book[k]
        codes.append(k)
    return torch.stack(codes, 1) if codes else torch.zeros(len(z), 0, dtype=torch.long)


def rvq_decode(codes, books, levels=None):
    levels = codes.shape[1] if levels is None else levels
    out = torch.zeros(len(codes), books[0].shape[1], dtype=books[0].dtype)
    for q in range(levels):
        out = out + books[q][codes[:, q]]
    return out


def rvq_train_forward(z, books, detach=True):
    residual, z_hat, codes, commit, codebook = z, 0.0, [], [], []
    for book in books:
        k = nearest(residual.detach(), book.detach())
        entry = book[k]
        commit.append(((residual - entry.detach()) ** 2).mean())
        codebook.append(((residual.detach() - entry) ** 2).mean())
        out = straight_through(residual, entry)
        z_hat = z_hat + out
        residual = residual - (out.detach() if detach else out)
        codes.append(k)
    return z_hat, torch.stack(codes, 1), commit, codebook


def _bound(z, levels, eps):
    size = torch.tensor(levels, dtype=z.dtype)
    half = (size - 1) * (1 + eps) / 2
    offset = torch.where(size % 2 == 0, 0.5, 0.0).to(z.dtype)
    return torch.tanh(z + torch.atanh(offset / half)) * half - offset


def fsq_digits(z, levels, eps=1e-3):
    return _bound(z, levels, eps).round().long() + torch.tensor([n // 2 for n in levels])


def fsq(z, levels, eps=1e-3):
    bounded = _bound(z, levels, eps)
    return straight_through(bounded, bounded.round()) / torch.tensor([n // 2 for n in levels], dtype=z.dtype)


def _basis(levels):
    return torch.tensor([math.prod(levels[:i]) for i in range(len(levels))])


def digits_to_index(digits, levels):
    return (digits * _basis(levels)).sum(-1)


def index_to_digits(index, levels):
    return index[:, None] // _basis(levels) % torch.tensor(levels)
