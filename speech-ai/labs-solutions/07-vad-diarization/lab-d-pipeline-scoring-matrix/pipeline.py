"""Reference: the chunk grid and the reconstruction of a hybrid pipeline (Lesson 7.6)."""
from __future__ import annotations

import numpy as np


def chunk_starts(total, size, hop):
    n = (total - size) // hop + 1 if total >= size else 0
    starts = [i * hop for i in range(n)]
    if n == 0 or starts[-1] + size < total:
        starts.append(n * hop)
    return starts


def overlap_add(chunked, starts, total):
    chunked = np.asarray(chunked, float)
    out, cover = np.zeros((total, *chunked.shape[2:])), np.zeros(total)
    for piece, s in zip(chunked, starts):
        n = min(len(piece), total - s)
        out[s: s + n] += piece[:n]
        cover[s: s + n] += 1
    return out / np.maximum(cover, 1).reshape(-1, *[1] * (out.ndim - 1))


def speaker_count(local, starts, total):
    mean = overlap_add(np.asarray(local).sum(2), starts, total)
    return np.floor(mean + 0.5 + 1e-9).astype(int)


def reconstruct(scores, count):
    scores = np.asarray(scores, float)
    rank = np.argsort(np.argsort(-scores, axis=1, kind="stable"), axis=1)
    return (rank < np.asarray(count)[:, None]) & (scores > 0)
