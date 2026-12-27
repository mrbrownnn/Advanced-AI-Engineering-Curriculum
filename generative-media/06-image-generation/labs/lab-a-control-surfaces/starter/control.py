"""A ControlNet branch for the toy denoiser (Lesson GM6.2). You write the TODOs.

Read Encoder and Denoiser in ../../_shared/nets.py first.
"""
from __future__ import annotations

from torch import nn


def zero_module(module: nn.Module) -> nn.Module:
    """Set every parameter (weights and biases) to zero, keep them trainable, return the module."""
    raise NotImplementedError("HINT: Lesson GM6.2 zeroes two kinds of parameter.")


class ControlledDenoiser(nn.Module):
    """A frozen base plus a trainable copy of its encoder.

    Attribute names are part of the contract, because trained weights are loaded by name:
      base      the given denoiser, all parameters frozen
      copy      a trainable copy of base.encoder that shares no tensor with it
      hint      nn.Sequential(nn.Conv2d(1, WIDTH, 3, 1, 1), nn.SiLU()), ordinary init
      zero_in   1x1 zero convolution WIDTH -> WIDTH, applied to hint(control)
      zero_out  nn.ModuleList of 1x1 zero convolutions, one per entry of Encoder.CHANNELS
    """

    def __init__(self, base: nn.Module):
        super().__init__()
        raise NotImplementedError("HINT: what must be independent of the base, and what must stay equal to it?")

    def forward(self, x, t, prompt, control=None, control_scale: float = 1.0):
        """Noise prediction. Without a control map this is exactly the base.

        Otherwise run the copy on x with zero_in(hint(control)) as stem_add and the base's own
        embedding (base.embed). Pass the copy's three maps through zero_out, multiply them by
        control_scale, and give them to the base as residuals.
        """
        raise NotImplementedError("HINT: follow the equation for y_c in Lesson GM6.2 from the inside out.")
