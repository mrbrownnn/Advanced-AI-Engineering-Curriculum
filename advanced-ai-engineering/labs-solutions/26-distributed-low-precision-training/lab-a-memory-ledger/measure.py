"""Measure what autograd really keeps between forward and backward. You write the TODO."""
from __future__ import annotations

import torch


def saved_activation_bytes(run, exclude=()) -> int:
    """Bytes of distinct storages that autograd saves while run() executes.

    run: a function that does a forward pass. exclude: tensors that are resident anyway, such
    as parameters. Two saved views of one storage count once. Keep the graph alive until you
    have counted, or freed memory can be reused and counted wrongly.
    """
    skip = {t.untyped_storage().data_ptr() for t in exclude}
    seen: dict[int, int] = {}

    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in skip:
            seen[storage.data_ptr()] = storage.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = run()
    total = sum(seen.values())
    del out
    return total
