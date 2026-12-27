"""Reference: two ways to train "who is active in this frame" (Lesson 7.5)."""
from __future__ import annotations

from itertools import combinations, permutations

import torch
import torch.nn.functional as F


def powerset_classes(k, m):
    return [c for size in range(m + 1) for c in combinations(range(k), size)]


def class_matrix(classes, k):
    return torch.tensor([[float(j in c) for j in range(k)] for c in classes])


def _talk_rank(y):
    """Rank of every slot by talk time in its chunk, 0 = most talkative, lower slot first on a tie."""
    order = torch.argsort(-y.sum(1), dim=1, stable=True)
    return torch.argsort(order, dim=1)


def to_classes(y, m):
    k = y.shape[2]
    active = y > 0.5
    rank = torch.where(active, _talk_rank(y)[:, None], k)            # inactive slots go last
    capped = active & (torch.argsort(torch.argsort(rank, dim=2, stable=True), dim=2) < m)
    matrix = class_matrix(powerset_classes(k, m), k)
    return (capped[:, :, None].float() == matrix).all(dim=3).float().argmax(dim=2)


def keep_most_talkative(y, k):
    if y.shape[2] <= k:
        return F.pad(y, (0, k - y.shape[2]))
    keep = torch.argsort(-y.sum(1), dim=1, stable=True)[:, :k].sort(dim=1).values
    return y.gather(2, keep[:, None].expand(-1, y.shape[1], -1))


def pit_bce(logits, y):
    losses = [F.binary_cross_entropy_with_logits(logits[:, :, list(p)], y, reduction="none").mean((1, 2))
              for p in permutations(range(y.shape[2]))]
    return torch.stack(losses).min(0).values.mean()


def pit_powerset(logits, y, m):
    logp, target = F.log_softmax(logits, dim=2), to_classes(y, m)
    k = y.shape[2]
    classes = powerset_classes(k, m)
    index = {c: i for i, c in enumerate(classes)}
    losses = []
    for p in permutations(range(k)):
        relabel = torch.tensor([index[tuple(sorted(p[j] for j in c))] for c in classes])
        losses.append(-logp.gather(2, relabel[target][:, :, None])[:, :, 0].mean(1))
    return torch.stack(losses).min(0).values.mean()


def decode_multilabel(logits, threshold):
    return torch.sigmoid(logits) >= threshold


def decode_powerset(logits, k, m):
    return class_matrix(powerset_classes(k, m), k)[logits.argmax(dim=2)] > 0.5
