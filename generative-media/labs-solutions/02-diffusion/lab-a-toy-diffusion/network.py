"""Provided. A small MLP, its training loop, and a wrapper that turns it into `predict`."""
from __future__ import annotations

import numpy as np
import torch

from objective import denoising_loss

torch.set_num_threads(1)


class Denoiser(torch.nn.Module):
    """[B, 2] points and [B] (or [1]) integer steps in, [B, 2] predictions out."""

    def __init__(self, T: int, width: int = 128):
        super().__init__()
        self.T = T
        self.register_buffer("freq", torch.pi * 2.0 ** torch.arange(6) / 2)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 + 12, width), torch.nn.ReLU(),
            torch.nn.Linear(width, width), torch.nn.ReLU(),
            torch.nn.Linear(width, width), torch.nn.ReLU(), torch.nn.Linear(width, 2))

    def forward(self, x, t):
        phase = (t.float() / self.T)[:, None] * self.freq
        when = torch.cat([phase.sin(), phase.cos()], dim=1).expand(len(x), -1)
        return self.net(torch.cat([x, when], dim=1))


def train(mix, abar, kind: str, *, steps: int = 2500, batch: int = 256, lr: float = 3e-3, seed: int = 0):
    """Return (net, t, loss): the network and the last quarter of the per-example losses."""
    torch.manual_seed(seed)
    rng = np.random.default_rng((seed, 1))
    net = Denoiser(len(abar))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    table = torch.tensor(np.asarray(abar), dtype=torch.float32)
    ts, losses = [], []
    for step in range(steps):
        x0 = torch.tensor(mix.sample(batch, rng), dtype=torch.float32)
        t = torch.randint(len(abar), (batch,))
        loss = denoising_loss(net, x0, t, torch.randn_like(x0), table, kind)
        opt.zero_grad()
        loss.mean().backward()
        opt.step()
        plan.step()
        if step >= steps * 3 // 4:
            ts.append(t)
            losses.append(loss.detach())
    return net, torch.cat(ts).numpy(), torch.cat(losses).numpy()


def as_predictor(net):
    def predict(x, t):
        with torch.no_grad():
            return net(torch.tensor(x, dtype=torch.float32), torch.tensor([int(t)])).double().numpy()
    return predict
