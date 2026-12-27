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
    raise NotImplementedError("HINT: list the linear layers in DiTBlock; each has in*out weights and out biases.")


def model_params(cfg: Config, include_frozen: bool = False) -> int:
    """Parameters of TinyDiT(cfg). include_frozen adds the fixed position embedding."""
    raise NotImplementedError("HINT: walk through TinyDiT.__init__ and count each layer outside the blocks once.")


def simple_flops(cfg: Config) -> int:
    """The Lesson GM4.3 formula: attention and MLP inside the blocks, nothing else."""
    raise NotImplementedError("HINT: Lesson GM4.3, with N from the config.")


def full_flops(cfg: Config) -> int:
    """simple_flops plus every matrix product that the lesson formula ignores."""
    raise NotImplementedError("HINT: which layers run once per token, and which once per sample?")


def relative_error(predicted: float, measured: float) -> float:
    """Signed error as a fraction of the measured value; negative when the prediction is too low."""
    raise NotImplementedError("HINT: divide by the measurement and keep the sign.")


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
