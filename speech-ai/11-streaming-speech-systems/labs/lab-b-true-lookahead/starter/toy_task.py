"""PROVIDED. Synthetic frame sequences, dynamic-chunk training, and a token error rate.

Each sequence is a run of symbols, 3 to 6 frames each. The evidence for the symbol at frame t
is weak at t and strong at t + 2, so future context helps. A random offset per sequence (a
"speaker") sits on top of every frame, so history helps too.
"""
from __future__ import annotations

import random

import torch
from torch import nn

from masks import training_chunk
from toy_encoder import ToyEncoder

SYMBOLS, DIM, LENGTH = 8, 8, 64
_CODE = torch.linalg.qr(torch.randn(DIM, DIM, generator=torch.Generator().manual_seed(5)))[0]


def batch(n, seed):
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    y = torch.zeros(n, LENGTH + 2, dtype=torch.long)
    for row in y:
        t, last = 0, -1
        while t < LENGTH + 2:
            s, d = rng.choice([k for k in range(SYMBOLS) if k != last]), rng.randint(3, 6)
            row[t:t + d], t, last = s, t + d, s
    late, now = _CODE[y[:, :-2]], _CODE[y[:, 2:]]              # late: the symbol of two frames ago
    x = 0.4 * now + 1.0 * late + 0.6 * torch.randn(n, 1, DIM, generator=g)
    return x + 0.2 * torch.randn(n, LENGTH, DIM, generator=g), y[:, 2:]


def train(max_chunk, full_context, dynamic_left, steps=300, seed=0):
    """Dynamic-chunk training with your `training_chunk`. The left context is unlimited unless
    dynamic_left is set; then it is drawn from 0..(number of chunks - 1)."""
    model, rng = ToyEncoder(d_in=DIM, d_out=SYMBOLS, layers=2, seed=seed), random.Random(seed)
    opt = torch.optim.Adam(model.parameters(), 8e-3)
    for step in range(steps):
        x, y = batch(16, 10_000 + step)
        chunk = training_chunk(rng.randint(1, LENGTH - 1), LENGTH, max_chunk, full_context)
        left = rng.randint(0, (LENGTH - 1) // chunk) if dynamic_left else -1
        loss = nn.functional.cross_entropy(model(x, chunk, left).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def collapse(frames):
    return [s for i, s in enumerate(frames) if i == 0 or s != frames[i - 1]]


def token_errors(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diag, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diag, row[j] = row[j], min(diag + (r != h), row[j] + 1, row[j - 1] + 1)
    return row[-1]


@torch.no_grad()
def evaluate(model, chunk, left=-1, n=100, seed=1):
    """(frame error rate, token error rate per sequence, frame error per position)."""
    x, y = batch(n, seed)
    pred = model(x, chunk, left).argmax(-1)
    wrong = (pred != y).float()
    ter = [token_errors(collapse(r.tolist()), collapse(p.tolist())) / len(collapse(r.tolist()))
           for r, p in zip(y, pred)]
    return wrong.mean().item(), ter, wrong.mean(0).tolist()
