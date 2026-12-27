"""Reference: open-loop evaluation in shared spaces (Lessons WM2.1-WM2.3)."""
from __future__ import annotations

import torch


@torch.no_grad()
def open_loop(model, batch, context, gen, samples=1):
    n = samples
    s = model.observe(batch.obs[:, :context], batch.actions[:, :context], gen)
    h, z = (s[k][:, -1].repeat_interleave(n, 0) for k in ("h", "z"))
    future = batch.actions[:, context:].repeat_interleave(n, 0)
    h, z = model.imagine(h, z, future, gen)
    split = lambda t: t.unflatten(0, (len(batch.obs), n))
    return split(model.decode(h, z)), split(model.predict_reward(h, z, future))


def error_by_horizon(pred, target, horizons):
    err = ((pred - target[:, None]) ** 2).mean((0, 1, 3))
    scale = target.flatten(0, 1).var(0, unbiased=False).mean()
    return {H: float(err[H - 1] / scale) for H in horizons}


def energy_score(samples, y):
    k = samples.shape[1]
    near = (samples - y[:, None]).norm(dim=-1).mean(1)
    if k == 1:
        return float(near.mean())
    spread = (samples[:, :, None] - samples[:, None]).norm(dim=-1).sum((1, 2)) / (k * (k - 1))
    return float((near - 0.5 * spread).mean())


def linear_probe_r2(train_x, train_y, test_x, test_y):
    one = lambda x: torch.cat([x, torch.ones(len(x), 1)], -1).double()
    a, b = one(train_x), train_y.double()
    w = torch.linalg.solve(a.T @ a + 1e-3 * torch.eye(a.shape[1], dtype=a.dtype), a.T @ b)
    residual = ((one(test_x) @ w - test_y) ** 2).mean()
    return float(1 - residual / test_y.double().var(unbiased=False))
