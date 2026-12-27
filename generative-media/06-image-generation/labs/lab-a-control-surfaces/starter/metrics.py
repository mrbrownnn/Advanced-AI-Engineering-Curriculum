"""Alignment, structure, and diversity metrics (Lessons GM6.2 and GM6.3). You write this file."""
from __future__ import annotations


def clip_score(image_emb, prompt_emb):
    """Per-row score [B]: 100 x cosine similarity, clipped at 0. Inputs [B, D], not normalized."""
    raise NotImplementedError("HINT: Lesson GM6.3 states the scaling, the clipping, and what is normalized.")


def edge_f1(edges, target, tol: int = 1):
    """Per-image F1 [B] between binary edge maps [B, 1, H, W], with a position tolerance.

    precision  share of pixels in `edges` with a target pixel within `tol` rows and columns
    recall     share of pixels in `target` with an edges pixel within `tol`
    Both maps empty: 1. Exactly one empty: 0.
    """
    raise NotImplementedError("HINT: dilate one map at a time. max_pool2d is a dilation.")


def diversity(features) -> float:
    """Mean Euclidean distance over all unordered pairs of different rows of [S, D]."""
    raise NotImplementedError("HINT: an image is not a pair with itself.")
