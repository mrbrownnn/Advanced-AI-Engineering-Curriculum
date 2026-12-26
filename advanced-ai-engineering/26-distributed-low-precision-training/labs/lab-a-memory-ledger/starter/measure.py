"""Measure what autograd really keeps between forward and backward. You write the TODO."""
from __future__ import annotations

import torch


def saved_activation_bytes(run, exclude=()) -> int:
    """Bytes of distinct storages that autograd saves while run() executes.

    run: a function that does a forward pass. exclude: tensors that are resident anyway, such
    as parameters. Two saved views of one storage count once. Keep the graph alive until you
    have counted, or freed memory can be reused and counted wrongly.
    """
    raise NotImplementedError("HINT: torch.autograd.graph.saved_tensors_hooks shows you each saved tensor. What identifies its memory?")
