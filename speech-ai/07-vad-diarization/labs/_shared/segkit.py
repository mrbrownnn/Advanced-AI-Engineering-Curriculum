"""Provided for LAB C. Synthetic multi-speaker chunks and a tiny segmentation network.

A chunk is 40 frames. Every speaker in it is a random vector drawn for that chunk only, so
the network cannot learn who a speaker is, only that two frames sound alike. A frame is the
sum of the active speakers' vectors plus noise. There is no audio.
"""
from __future__ import annotations

import numpy as np
import torch

torch.set_num_threads(1)
FRAMES, DIM = 40, 8


def chunks(seed, n: int, speakers: int, noise: float = 0.4, busy: float = 0.42):
    """(x [n, FRAMES, DIM], y [n, FRAMES, speakers]) as float tensors.

    Each speaker switches on and off independently, with turns of about 12 frames. `busy`
    is the share of time that each of them talks, so overlap depth follows from chance.
    """
    rng = np.random.default_rng(seed)
    off = 1 / 12
    on = off * busy / (1 - busy)
    y = np.zeros((n, FRAMES, speakers), bool)
    state = rng.random((n, speakers)) < busy
    for t in range(FRAMES):
        flip = rng.random((n, speakers)) < np.where(state, off, on)
        state = state ^ flip
        y[:, t] = state
    voice = rng.normal(0, 1, (n, speakers, DIM))
    x = np.einsum("nts,nsd->ntd", y, voice) + rng.normal(0, noise, (n, FRAMES, DIM))
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


class SegNet(torch.nn.Module):
    """Two self-attention layers: a frame finds the other frames of the chunk that sound alike."""

    def __init__(self, outputs: int, hidden: int = 64):
        super().__init__()
        layer = torch.nn.TransformerEncoderLayer(hidden, 4, 96, dropout=0.0, batch_first=True, norm_first=True)
        self.net = torch.nn.Sequential(torch.nn.Linear(DIM, hidden),
                                       torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False),
                                       torch.nn.Linear(hidden, outputs))

    def forward(self, x):
        return self.net(x)


def train(outputs: int, loss_fn, x, y, steps: int = 500, batch: int = 32, seed: int = 0) -> SegNet:
    """loss_fn(logits [b, FRAMES, outputs], y [b, FRAMES, K]) -> scalar. Same data order for every loss."""
    torch.manual_seed(seed)
    model = SegNet(outputs)
    opt = torch.optim.Adam(model.parameters(), 4e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-3, total_steps=steps)
    order = np.random.default_rng(seed)
    for _ in range(steps):
        pick = torch.tensor(order.integers(0, len(x), batch))
        loss = loss_fn(model(x[pick]), y[pick])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.final_loss = float(loss.detach())
    return model.eval()


@torch.no_grad()
def predict(model, x):
    return model(x)
