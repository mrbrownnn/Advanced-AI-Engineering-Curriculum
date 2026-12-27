"""Fit RVQ codebooks to fixed features with k-means, level by level. Uses your Lab B functions."""
import torch

from quantizers import nearest, rvq_decode, rvq_encode

torch.set_num_threads(1)


def kmeans(x, size, iterations=8, seed=0):
    """[size, d] centres. An empty cluster restarts at a random point."""
    rng = torch.Generator().manual_seed(seed)
    centres = x[torch.randperm(len(x), generator=rng)[:size]].clone()
    for _ in range(iterations):
        idx = nearest(x, centres)
        count = torch.bincount(idx, minlength=size)
        total = torch.zeros_like(centres).index_add_(0, idx, x)
        full = count > 0
        centres[full] = total[full] / count[full, None]
        centres[~full] = x[torch.randint(len(x), (int((~full).sum()),), generator=rng)]
    return centres


def fit_rvq(x, size, levels, seed=0):
    """List of `levels` codebooks [size, d]. Level q is fitted to what levels 1..q-1 leave over."""
    books = []
    for q in range(levels):
        left = x if q == 0 else x - rvq_decode(rvq_encode(x, books), books)
        books.append(kmeans(left, size, seed=seed + q))
    return books
