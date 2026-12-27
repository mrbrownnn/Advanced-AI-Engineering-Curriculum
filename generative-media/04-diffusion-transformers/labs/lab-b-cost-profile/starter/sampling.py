"""One guided denoiser evaluation. You write the TODO."""
from __future__ import annotations

import torch


def guided_eps(model, x, t, y, null_class: int, scale: float, batched: bool = True) -> torch.Tensor:
    """Classifier-free guidance: eps_null + scale * (eps_y - eps_null), on all channels.

    model(x, t, y) takes a batch x of shape (B, C, H, W) with t and y of shape (B,).
    batched=True makes one call on 2B samples; batched=False makes two calls on B samples.
    Both return the same values up to rounding. At scale == 1 the null branch cancels, so run only
    the conditional branch: one call on B samples.

    The reference DiT guides only the first three channels by default. This lab does not.
    """
    raise NotImplementedError("HINT: count the samples that go through the model in each of the three cases.")
