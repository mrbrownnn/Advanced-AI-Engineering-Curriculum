"""Column-parallel and row-parallel linear layers (Lesson 20.3). You write this file.

A full weight has shape (out_features, in_features), as in torch.nn.Linear, and the full layer
is y = x @ weight.T + bias. `group` gives group.size, group.rank, group.all_reduce(t) (sum) and
group.all_gather(t) (concatenate on the last dimension, in rank order).
"""
from __future__ import annotations

import torch


def shard_range(total: int, size: int, rank: int) -> slice:
    """The part of `total` items that `rank` owns. Raise ValueError if they do not split evenly."""
    raise NotImplementedError("HINT: consecutive runs of equal length.")


class ColumnParallelLinear:
    """Every rank gets the full input and computes a part of the OUTPUT features."""

    def __init__(self, weight, bias, group, gather_output: bool = False):
        """weight and bias are the full tensors (bias may be None). Keep only this rank's part."""
        raise NotImplementedError(
            "HINT: which dimension of an (out, in) weight holds output features? Does the "
            "bias split too?")

    def __call__(self, x):
        """Local output, or the full output on every rank when gather_output is true."""
        raise NotImplementedError(
            "HINT: communicate only when the full output is needed and there is more than "
            "one rank.")


class RowParallelLinear:
    """Every rank sees a part of the INPUT features. The partial sums add up to the full output."""

    def __init__(self, weight, bias, group, input_is_parallel: bool = True):
        """weight and bias are the full tensors. Keep this rank's part of the weight."""
        raise NotImplementedError(
            "HINT: the partial results are summed. How many times may the bias be in that "
            "sum?")

    def __call__(self, x):
        """Full output on every rank. When input_is_parallel is false, x is the full input: take your part."""
        raise NotImplementedError(
            "HINT: slice if needed, multiply, then sum over the ranks (not when there is "
            "only one).")
