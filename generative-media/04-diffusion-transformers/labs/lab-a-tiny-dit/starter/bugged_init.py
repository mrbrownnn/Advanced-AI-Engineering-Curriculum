"""Weight preparation for a training run.

`prepare(model)` is called once, before the optimizer is built. It re-draws the block
weights from a seeded generator, so a run can be repeated, and sets the starting point of
the residual branches.
"""
from __future__ import annotations

import torch
from torch import nn


def prepare(model, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    for block in model.blocks:
        for layer in (block.attn.qkv, block.attn.proj, block.mlp.fc1, block.mlp.proj):
            nn.init.xavier_uniform_(layer.weight, generator=gen)
            nn.init.zeros_(layer.bias)
        for layer in (block.attn.proj, block.mlp.proj):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(block.adaLN[-1].weight)
        nn.init.zeros_(block.adaLN[-1].bias)
    nn.init.zeros_(model.final.adaLN[-1].weight)
    nn.init.zeros_(model.final.adaLN[-1].bias)
    nn.init.zeros_(model.final.linear.weight)
    nn.init.zeros_(model.final.linear.bias)
