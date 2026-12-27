"""A tiny CTC encoder and its training loop, for Labs B and E. Not part of any exercise."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from toy_speech import DIM

torch.set_num_threads(1)


class TinyEncoder(nn.Module):
    """log2(subsampling) stride-2 convolutions, one convolution-and-attention block, one CTC head."""

    def __init__(self, n_out: int, subsampling: int, d: int = 64, heads: int = 4, attention: bool = True):
        super().__init__()
        steps = {2: 1, 4: 2, 8: 3}[subsampling]
        self.down = nn.ModuleList(nn.Conv1d(DIM if i == 0 else d, d, 3, stride=2, padding=1) for i in range(steps))
        self.conv = nn.Conv1d(d, d, 5, padding=2)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d) if attention else None
        self.mix = nn.Linear(d, d)
        self.heads = heads
        self.out = nn.Linear(d, n_out)

    def forward(self, x):
        """(B, N, DIM) -> log posteriors (B, ceil(N / subsampling), n_out)."""
        x = x.transpose(1, 2)
        for c in self.down:
            x = F.gelu(c(x))
        x = x + F.gelu(self.conv(x))
        x = self.norm1(x.transpose(1, 2))
        if self.qkv is not None:
            b, t, d = x.shape
            q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            score = q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5
            x = self.norm2(x + self.mix((score.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d)))
        return self.out(x).log_softmax(-1)


def batch_feats(utts):
    n = [len(u.feats) for u in utts]
    x = torch.zeros(len(utts), max(n), DIM)
    for i, u in enumerate(utts):
        x[i, :n[i]] = torch.from_numpy(u.feats).float()
    return x, torch.tensor(n)


def train_ctc(model, utts, targets, subsampling: int, steps: int, batch: int = 32, lr: float = 3e-3,
              seed: int = 0, prior_weight: float = 0.0):
    """CTC with zero_infinity on, as many recipes have it. Returns the loss of each step.

    prior_weight > 0 subtracts that multiple of the log label prior from the log posteriors inside
    the loss. The prior is a running average of the model's own mean posteriors.
    """
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.2)
    losses, prior = [], None
    for _ in range(steps):
        pick = rng.integers(0, len(utts), batch)
        x, n = batch_feats([utts[i] for i in pick])
        lp = model(x)
        t = torch.div(n + subsampling - 1, subsampling, rounding_mode="floor")
        if prior_weight:
            mask = torch.arange(lp.shape[1])[None] < t[:, None]
            mean = lp.detach().exp()[mask].mean(0)
            prior = mean if prior is None else 0.9 * prior + 0.1 * mean
            # F.ctc_loss returns a wrong gradient for scores that are not normalised over the labels
            # (checked by finite differences), so normalise here and put the constant back below.
            lp = lp - prior_weight * (prior + 1e-4).log()
            norm = torch.logsumexp(lp, -1)
            lp = lp - norm[..., None]
            constant = (norm * mask).sum(1)
        y = [torch.tensor(targets[i]) for i in pick]
        u = torch.tensor([len(v) for v in y])
        loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(y), t, u, zero_infinity=True)
        if prior_weight:
            loss = loss - (constant / u).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def log_posteriors(model, utt) -> np.ndarray:
    """(T, K) for one utterance, no padding."""
    return model(torch.from_numpy(utt.feats).float()[None])[0].double().numpy()


def greedy_ids(lp, blank: int = 0) -> list[int]:
    best = lp.argmax(1)
    return [int(c) for i, c in enumerate(best) if c != blank and (i == 0 or c != best[i - 1])]
