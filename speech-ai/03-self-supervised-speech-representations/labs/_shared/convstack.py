"""Toy convolutional front end with the strides and kernels of Lesson 3.2. Provided plumbing.

Weights are random or trained on synthetic tones. It is not a released checkpoint: only the
kernel list, the strides and the place of the normalization layer follow the lesson.
"""
from __future__ import annotations

import torch
from torch import nn

SAMPLE_RATE = 16000
KERNELS = (10, 3, 3, 3, 3, 2, 2)
STRIDES = (5, 2, 2, 2, 2, 2, 2)
DOC_KERNELS = (10, 3, 3, 3, 3, 3, 3)      # the docstring values of Lesson 3.2


class _ChannelLayerNorm(nn.Module):
    """Layer norm over channels, separately at every time step."""
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvStack(nn.Module):
    """(batch, samples) -> (batch, frames, channels). No padding inside the convolutions.

    norm  "none"; "group": one group per channel after the first block, statistics over time;
          "layer": layer norm over channels after every block.
    """
    def __init__(self, kernels=KERNELS, strides=STRIDES, channels=8, norm="none", seed=0):
        super().__init__()
        if norm not in ("none", "group", "layer"):
            raise ValueError(f"unknown norm {norm!r}")
        torch.manual_seed(seed)
        blocks, width = [], 1
        for i, (k, s) in enumerate(zip(kernels, strides, strict=True)):
            blocks.append(nn.Conv1d(width, channels, k, stride=s, bias=norm != "group"))
            if norm == "group" and i == 0:
                blocks.append(nn.GroupNorm(channels, channels))
            elif norm == "layer":
                blocks.append(_ChannelLayerNorm(channels))
            blocks.append(nn.GELU())
            width = channels
        self.blocks = nn.Sequential(*blocks)
        self.norm = norm

    def forward(self, wave):
        return self.blocks(wave.unsqueeze(1)).transpose(1, 2)
