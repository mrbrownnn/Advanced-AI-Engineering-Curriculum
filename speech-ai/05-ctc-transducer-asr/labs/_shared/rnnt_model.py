"""Lab C data and a tiny transducer. Not part of any exercise.

Token streams are synthetic: each token has a random feature vector that is held for 1-5 frames.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(1)
DIM = 12


class TinyTransducer(nn.Module):
    """Convolutional encoder, one-token prediction network, additive joiner, and two linear
    heads for the simple (additive) loss."""

    def __init__(self, n_classes: int, d: int = 48, dim: int = DIM):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, d, 3, padding=1)
        self.conv2 = nn.Conv1d(d, d, 3, padding=1)
        self.embed = nn.Embedding(n_classes, d)
        self.out = nn.Linear(d, n_classes)
        self.simple_am = nn.Linear(d, n_classes)
        self.simple_lm = nn.Linear(d, n_classes)

    def encode(self, x):
        """(B, T, DIM) -> (B, T, d)."""
        h = F.gelu(self.conv1(x.transpose(1, 2)))
        return (h + F.gelu(self.conv2(h))).transpose(1, 2)

    def predict(self, targets, blank: int):
        """(B, U) -> (B, U + 1, d). Position u has seen the first u tokens; the start symbol is the blank."""
        start = torch.full_like(targets[:, :1], blank)
        return self.embed(torch.cat([start, targets], 1))

    def joiner(self, enc, pred):
        """Broadcasts over any leading shape: (..., d) and (..., d) -> logits (..., V)."""
        return self.out(torch.tanh(enc + pred))


def tokens_dataset(n: int, seed: int, n_tokens: int, blank: int, u_range=(3, 12), noise: float = 0.7):
    """n pairs (features (T, DIM) float32, token ids). Ids skip the blank index."""
    vec = np.random.default_rng(99).normal(size=(n_tokens, DIM))
    ids = [i for i in range(n_tokens + 1) if i != blank]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        y = rng.integers(0, n_tokens, int(rng.integers(*u_range)))
        frames = [np.zeros(DIM)] * 2
        for k in y:
            frames += [vec[k]] * int(rng.integers(1, 6))
            frames += [np.zeros(DIM)] * int(rng.random() < 0.3)
        x = np.stack(frames + [np.zeros(DIM)] * 2)
        out.append(((x + rng.normal(0, noise, x.shape)).astype(np.float32), [ids[k] for k in y]))
    return out


def collate(items):
    """(x, targets, T lengths, U lengths), padded with zeros. Padding target ids are never scored."""
    t, u = [len(x) for x, _ in items], [len(y) for _, y in items]
    x = torch.zeros(len(items), max(t), items[0][0].shape[1])
    y = torch.zeros(len(items), max(u), dtype=torch.long)
    for i, (a, b) in enumerate(items):
        x[i, :t[i]], y[i, :u[i]] = torch.from_numpy(a), torch.tensor(b)
    return x, y, torch.tensor(t), torch.tensor(u)


@torch.no_grad()
def greedy_decode(model, x, blank: int, max_per_frame: int = 5) -> list[int]:
    """Standard greedy search: a token keeps the frame, a blank moves to the next one."""
    enc = model.encode(torch.from_numpy(x)[None])[0]
    out, last = [], blank
    for frame in enc:
        for _ in range(max_per_frame):
            k = int(model.joiner(frame, model.embed.weight[last]).argmax())
            if k == blank:
                break
            out.append(k)
            last = k
    return out
