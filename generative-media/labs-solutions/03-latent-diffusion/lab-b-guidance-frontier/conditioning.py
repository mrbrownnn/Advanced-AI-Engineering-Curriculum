"""How a prompt reaches the latent (reference)."""
from __future__ import annotations

import numpy as np


def pack_prompt(content, max_length: int, bos: int, eos: int, pad: int):
    room = max_length - 2
    kept, dropped = list(content[:room]), list(content[room:])
    ids = [bos, *kept, eos]
    return ids + [pad] * (max_length - len(ids)), dropped


def cross_attention(z, context, wq, wk, wv):
    q, k, v = z @ wq, context @ wk, context @ wv
    score = q @ k.T / np.sqrt(q.shape[-1])
    weight = np.exp(score - score.max(-1, keepdims=True))
    weight /= weight.sum(-1, keepdims=True)
    return weight @ v, weight
