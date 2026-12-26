"""Provided. Seeded synthetic inputs."""
from __future__ import annotations

import numpy as np


def expert_assignments(experts: int, tokens: int, top_k: int, skew: float, seed: int) -> list[int]:
    """Assignments per expert. Popularity is 1 / rank**skew in a random expert order.

    Each token goes to top_k different experts.
    """
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, experts + 1) ** skew
    logits = np.log(rng.permutation(p / p.sum()))
    keys = logits + rng.gumbel(size=(tokens, experts))
    chosen = np.argpartition(-keys, top_k - 1, axis=1)[:, :top_k]
    return np.bincount(chosen.ravel(), minlength=experts).tolist()


def contiguous_placement(experts: int, ranks: int) -> list[list[int]]:
    """Expert ids in order, the same number on every rank."""
    k = experts // ranks
    return [list(range(r * k, (r + 1) * k)) for r in range(ranks)]


def mixed_work(stage_ms, chunk_ms: float, chunk_share: float, seed: int, batches: int, steps: int):
    """work(batch, step, stage): decode time, plus chunk_ms when that batch-step carries a prefill chunk.

    A chunk visits every stage of its step, so the extra time is the same on all stages.
    """
    has_chunk = np.random.default_rng(seed).random((batches, steps)) < chunk_share
    return lambda b, k, i: stage_ms[i] + (chunk_ms if has_chunk[b, k] else 0.0)
