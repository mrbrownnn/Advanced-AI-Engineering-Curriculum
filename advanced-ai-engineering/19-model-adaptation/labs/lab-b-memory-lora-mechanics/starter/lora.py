"""LoRA from scratch (Lesson 19.3). You write this file.

Shapes: base weight W is [d_out, d_in]. A is [r, d_in]. B is [d_out, r].
Labs A and D import this file, so keep the names.
"""
from __future__ import annotations

import torch
from torch import nn


def lora_scaling(alpha: float, r: int, rslora: bool = False) -> float:
    """The multiplier s of the update. Raise ValueError when r < 1."""
    raise NotImplementedError("HINT: Lesson 19.3 gives two rules. They differ in what divides alpha.")


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update.

    base    a module with in_features, out_features, and a [d_out, d_in] `weight`; no bias.
            It is nn.Linear, or the provided FourBitLinear (which cannot be merged into).
    After construction these attributes exist:
        base            the same object that was passed in, all of its parameters frozen
        lora_A, lora_B  nn.Parameter in fp32, also when the base is bf16
        scaling         float
        merged          bool, False at the start
    Initialization: A is Kaiming-uniform with a = sqrt(5), drawn from the global torch
    generator. B makes the wrapped layer equal to the base at step 0.
    """

    def __init__(self, base: nn.Module, r: int, alpha: float, rslora: bool = False):
        super().__init__()
        raise NotImplementedError("HINT: which of A and B must be zero, and why not both?")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Output has the dtype of the base output. The adapter path runs in fp32.

        Do not build the [d_out, d_in] matrix here. While merged, the base output is the answer.
        """
        raise NotImplementedError("HINT: compress first, then expand. What does the merged base already contain?")

    def delta_weight(self) -> torch.Tensor:
        """The [d_out, d_in] matrix, in fp32, that the adapter adds to the base weight."""
        raise NotImplementedError("HINT: Lesson 19.3 writes the adapted weight as W plus one term.")

    def merge(self) -> None:
        """Add the update to base.weight in place, in the dtype of the base. A second call does nothing.

        Raise TypeError if the base is not an nn.Linear.
        """
        raise NotImplementedError("HINT: add in fp32, then round once to the base dtype.")

    def unmerge(self) -> None:
        """Subtract the update again. Does nothing when the adapter is not merged."""
        raise NotImplementedError("HINT: the mirror image of merge. Is it exact in every dtype?")


def apply_lora(model: nn.Module, targets, r: int, alpha: float, rslora: bool = False) -> list[str]:
    """Freeze the whole model, then wrap every target layer in place.

    targets  names such as "q_proj". A layer matches when the last part of its dotted name
             equals a target exactly. The layer may be an nn.Linear or a FourBitLinear.
    Return the sorted full names of the wrapped layers. Raise ValueError if any target
    matched nothing: a silent miss would train fewer parameters than the manifest says.
    """
    raise NotImplementedError("HINT: collect the matches first. Replacing modules while you iterate is a trap.")
