"""Reference: late-interaction scoring, bounded reranking, cost, and the frontier."""
from __future__ import annotations

import math

import numpy as np


def maxsim(Q: np.ndarray, D: np.ndarray) -> float:
    if len(Q) == 0 or len(D) == 0:
        return 0.0
    return float((np.asarray(Q) @ np.asarray(D).T).max(axis=1).sum())


def pooled_cosine(Q: np.ndarray, D: np.ndarray) -> float:
    if len(Q) == 0 or len(D) == 0:
        return 0.0
    q, d = np.mean(Q, axis=0), np.mean(D, axis=0)
    n = np.linalg.norm(q) * np.linalg.norm(d)
    return float(q @ d / n) if n > 0 else 0.0


def rerank(candidates, score_fn, depth: int) -> list:
    head = [(-score_fn(d), i, d) for i, d in enumerate(candidates[:depth])]
    return [d for _, _, d in sorted(head, key=lambda x: x[:2])] + list(candidates[depth:])


def rerank_cost(lengths, batch_size: int, max_len: int) -> dict:
    cut = [min(n, max_len) for n in lengths]
    batches = [cut[i:i + batch_size] for i in range(0, len(cut), batch_size)]
    padded = [len(b) * max(b) for b in batches]
    return {"batches": len(batches), "padded_tokens": sum(padded), "real_tokens": sum(cut),
            "peak_batch_tokens": max(padded, default=0),
            "truncated": sum(n > max_len for n in lengths)}


def pareto(points: list[dict], cost: str, quality: str) -> list[dict]:
    out, best = [], -math.inf
    for p in sorted(points, key=lambda p: (p[cost], -p[quality])):
        if p[quality] > best:
            out.append(p)
            best = p[quality]
    return out
