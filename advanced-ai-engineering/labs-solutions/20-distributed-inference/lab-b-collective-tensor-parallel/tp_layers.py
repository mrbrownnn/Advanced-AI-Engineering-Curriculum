"""Column-parallel and row-parallel linear layers (Lesson 20.3). You write this file.

A full weight has shape (out_features, in_features), as in torch.nn.Linear, and the full layer
is y = x @ weight.T + bias. `group` gives group.size, group.rank, group.all_reduce(t) (sum) and
group.all_gather(t) (concatenate on the last dimension, in rank order).
"""
from __future__ import annotations

import torch


def shard_range(total: int, size: int, rank: int) -> slice:
    """The part of `total` items that `rank` owns. Raise ValueError if they do not split evenly."""
    if total % size:
        raise ValueError(f"{total} does not split over {size} ranks")
    k = total // size
    return slice(rank * k, (rank + 1) * k)


class ColumnParallelLinear:
    """Every rank gets the full input and computes a part of the OUTPUT features."""

    def __init__(self, weight, bias, group, gather_output: bool = False):
        """weight and bias are the full tensors (bias may be None). Keep only this rank's part."""
        mine = shard_range(weight.shape[0], group.size, group.rank)
        self.weight = weight[mine].clone()
        self.bias = None if bias is None else bias[mine].clone()
        self.group, self.gather_output = group, gather_output

    def __call__(self, x):
        """Local output, or the full output on every rank when gather_output is true."""
        y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        if self.gather_output and self.group.size > 1:
            y = self.group.all_gather(y)
        return y


class RowParallelLinear:
    """Every rank sees a part of the INPUT features. The partial sums add up to the full output."""

    def __init__(self, weight, bias, group, input_is_parallel: bool = True):
        """weight and bias are the full tensors. Keep this rank's part of the weight."""
        mine = shard_range(weight.shape[1], group.size, group.rank)
        self.weight = weight[:, mine].clone()
        self.bias = bias if group.rank == 0 else None
        self.group, self.input_is_parallel, self.mine = group, input_is_parallel, mine

    def __call__(self, x):
        """Full output on every rank. When input_is_parallel is false, x is the full input: take your part."""
        if not self.input_is_parallel:
            x = x[..., self.mine]
        y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        return self.group.all_reduce(y) if self.group.size > 1 else y
