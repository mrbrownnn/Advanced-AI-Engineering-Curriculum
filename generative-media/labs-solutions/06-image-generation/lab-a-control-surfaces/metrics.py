"""Reference: alignment, structure, and diversity metrics (Lessons GM6.2 and GM6.3)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def clip_score(image_emb, prompt_emb):
    return (100 * F.cosine_similarity(image_emb, prompt_emb, dim=-1)).clamp_min(0)


def _dilate(edges, tol):
    return F.max_pool2d(edges, 2 * tol + 1, 1, tol)


def edge_f1(edges, target, tol: int = 1):
    n, m = edges.sum((1, 2, 3)), target.sum((1, 2, 3))
    precision = (edges * _dilate(target, tol)).sum((1, 2, 3)) / n.clamp_min(1)
    recall = (target * _dilate(edges, tol)).sum((1, 2, 3)) / m.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return torch.where((n == 0) & (m == 0), torch.ones_like(f1), f1)


def diversity(features) -> float:
    return float(torch.pdist(features).mean())
