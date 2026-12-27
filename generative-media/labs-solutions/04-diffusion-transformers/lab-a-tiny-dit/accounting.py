"""Parameters and FLOPs from the configuration alone (Lessons GM4.2 and GM4.3).

Convention: one multiply plus one add is 2 FLOPs. Counts are per sample (batch 1) and for
one forward pass. Count matrix products only: no biases, norms, activations or softmax.
"""
from __future__ import annotations

import torch
from torch.utils.flop_counter import FlopCounterMode

from dit import T_FREQ, Config


def block_params(d: int) -> int:
    """All weights and biases of one DiTBlock of width d, adaLN layer included."""
    attention = 4 * d * d + 4 * d
    mlp = 8 * d * d + 5 * d
    return attention + mlp + 6 * d * d + 6 * d


def model_params(cfg: Config, include_frozen: bool = False) -> int:
    """Parameters of TinyDiT(cfg). include_frozen adds the fixed position embedding."""
    d, patch_values = cfg.width, cfg.patch ** 2 * cfg.channels
    out_values = cfg.patch ** 2 * cfg.out_channels
    total = cfg.depth * block_params(d)
    total += patch_values * d + d                       # patch embedding
    total += T_FREQ * d + d + d * d + d                 # timestep MLP
    total += (cfg.classes + 1) * d                      # class table with the null row
    total += 2 * d * d + 2 * d + d * out_values + out_values
    return total + (cfg.tokens * d if include_frozen else 0)


def simple_flops(cfg: Config) -> int:
    """The Lesson GM4.3 formula: attention and MLP inside the blocks, nothing else."""
    N, d = cfg.tokens, cfg.width
    return cfg.depth * (24 * N * d * d + 4 * N * N * d)


def full_flops(cfg: Config) -> int:
    """simple_flops plus every matrix product that the lesson formula ignores."""
    N, d = cfg.tokens, cfg.width
    per_sample = cfg.depth * 6 * d * d + T_FREQ * d + d * d + 2 * d * d
    per_token = cfg.patch ** 2 * (cfg.channels + cfg.out_channels) * d
    return simple_flops(cfg) + 2 * (per_sample + N * per_token)


def relative_error(predicted: float, measured: float) -> float:
    """Signed error as a fraction of the measured value; negative when the prediction is too low."""
    return (predicted - measured) / measured


def profile_flops(model, *inputs) -> int:
    """Provided. PyTorch's own counter; it counts a multiply-add as 2 FLOPs."""
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(*inputs)
    return counter.get_total_flops()


def example_inputs(cfg: Config, device: str = "cpu", batch: int = 1):
    """Provided. Inputs with the right shapes for TinyDiT(cfg)."""
    x = torch.zeros(batch, cfg.channels, cfg.latent, cfg.latent, device=device)
    ids = torch.zeros(batch, dtype=torch.long, device=device)
    return x, ids, ids
