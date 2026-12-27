"""Open-loop error averaged over many start points of each held-out sequence.

One start point per sequence wastes data. This evaluator filters each sequence once and
then predicts `horizon` frames ahead from several starts. Uses your RSSM methods.
"""
from __future__ import annotations

import torch

from world import POSITION


@torch.no_grad()
def predict(model, batch, start: int, horizon: int, gen) -> torch.Tensor:
    """Frames [B, horizon, OBS_DIM] for steps start .. start + horizon - 1, given frames before start."""
    s = model.observe(batch.obs, batch.actions, gen)
    h, z = s["h"][:, start - 1], s["z"][:, start - 1]
    frames = []
    for k in range(horizon):
        h = model.recurrent(h, z, batch.actions[:, start + k])
        z = model.sample(model.prior(h), gen)
        frames.append(model.decode(h, z))
    return torch.stack(frames, 1)


def rolling_error(model, batch, horizon: int, gen, first: int = 5, stride: int = 10) -> list[float]:
    """Normalized position error at prediction steps 1..horizon, averaged over starts. 1 = mean frame."""
    target = batch.obs[..., POSITION]
    starts = range(first, target.shape[1] - horizon + 1, stride)
    err = sum(((predict(model, batch, s, horizon, gen)[..., POSITION] - target[:, s:s + horizon]) ** 2).mean((0, 2))
              for s in starts) / len(starts)
    return (err / target.flatten(0, 1).var(0, unbiased=False).mean()).tolist()
