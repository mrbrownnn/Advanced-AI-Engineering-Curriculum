"""Measurements that locate a reconstruction failure (reference)."""
from __future__ import annotations

import math

import torch


def psnr(x, y, box=None) -> float:
    if box is not None:
        top, left, side = box
        x = x[..., top:top + side, left:left + side]
        y = y[..., top:top + side, left:left + side]
    mse = float(((x - y) ** 2).mean())
    return math.inf if mse == 0 else -10 * math.log10(mse)


def optimize_latent(decode, target, z0, boxes, steps: int = 200, lr: float = 0.2):
    mask = torch.zeros_like(target)
    for i, (top, left, side) in enumerate(boxes):
        mask[i, :, top:top + side, left:left + side] = 1
    area = mask.sum((1, 2, 3))

    def errors(z):
        return (((decode(z) - target) ** 2) * mask).sum((1, 2, 3)) / area

    z = z0.detach().clone().requires_grad_(True)
    best_z = z0.detach().clone()
    best = torch.full_like(area, math.inf)
    opt = torch.optim.Adam([z], lr=lr)
    for step in range(steps + 1):
        err = errors(z)
        better = err.detach() < best
        best = torch.where(better, err.detach(), best)
        best_z[better] = z.detach()[better]
        if step < steps:
            opt.zero_grad()
            err.sum().backward()
            opt.step()
    return best_z


def diagnose(round_trip_db: float, best_db: float, need_db: float) -> str:
    if round_trip_db >= need_db:
        return "ok"
    return "encoder loss" if best_db >= need_db else "decoder range suspected"


def _starts(size: int, tile: int, stride: int) -> list[int]:
    if size <= tile:
        return [0]
    return [*range(0, size - tile, stride), size - tile]


def decode_tiled(decode, z, tile: int, overlap: int, f: int):
    if not 0 <= overlap < tile:
        raise ValueError("need 0 <= overlap < tile")
    n, _, h, w = z.shape
    total = weight = None
    for top in _starts(h, tile, tile - overlap):
        for left in _starts(w, tile, tile - overlap):
            part = decode(z[:, :, top:top + tile, left:left + tile])
            ph, pw = part.shape[-2:]
            ramp = [torch.minimum(torch.arange(1, s + 1), torch.arange(s, 0, -1)).clamp(max=overlap * f + 1).to(part)
                    for s in (ph, pw)]
            window = ramp[0][:, None] * ramp[1][None, :]
            if total is None:
                total = part.new_zeros(n, part.shape[1], h * f, w * f)
                weight = part.new_zeros(h * f, w * f)
            region = (slice(top * f, top * f + ph), slice(left * f, left * f + pw))
            total[(..., *region)] += part * window
            weight[region] += window
    return total / weight


def overflow_layers(peaks, limit: float = 65504.0) -> list[str]:
    return [name for name, peak in peaks if not peak <= limit]
