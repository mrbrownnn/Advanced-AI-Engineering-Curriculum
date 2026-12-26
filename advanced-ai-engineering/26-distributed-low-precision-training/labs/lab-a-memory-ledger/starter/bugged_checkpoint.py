"""Activation checkpointing for one segment: keep the input, replay the segment in backward."""
from __future__ import annotations

import torch


class _Segment(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fn, x):
        ctx.fn = fn
        with torch.no_grad():
            out = fn(x)
        ctx.rng_state = torch.get_rng_state()
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x = ctx.saved_tensors[0].detach().requires_grad_()
        with torch.random.fork_rng(devices=[]):     # leave the caller's random stream alone
            torch.set_rng_state(ctx.rng_state)
            with torch.enable_grad():
                out = ctx.fn(x)
        torch.autograd.backward(out, grad_out)      # also fills .grad of the parameters in fn
        return None, x.grad


def checkpoint(fn, x):
    """fn(x), storing only x. x must require grad."""
    return _Segment.apply(fn, x)
