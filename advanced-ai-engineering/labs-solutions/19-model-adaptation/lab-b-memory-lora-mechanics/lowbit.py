"""Provided. A frozen 4-bit linear layer and a peak-memory meter for CPU tensors.

The 4-bit format is uniform and symmetric with one fp32 scale per block of 64 weights.
It is not NF4 and it has no double quantization. It keeps what matters for the memory
question: half a byte per weight, plus scales, plus a dequantization on every use.
"""
from __future__ import annotations

import weakref

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

BLOCK = 64


class _FrozenMatmul(torch.autograd.Function):
    """x @ W^T for a 4-bit W. Backward dequantizes again instead of keeping a full-precision copy."""

    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        return F.linear(x, layer.weight.to(x.dtype))

    @staticmethod
    def backward(ctx, grad):
        return grad @ ctx.layer.weight.to(grad.dtype), None


class FourBitLinear(nn.Module):
    """Frozen replacement for nn.Linear(bias=False). `weight` returns the dequantized fp32 matrix."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        blocks = linear.weight.detach().float().reshape(-1, BLOCK)
        scale = blocks.abs().amax(1, keepdim=True).clamp_min(1e-8) / 7
        q = (blocks / scale).round().clamp(-7, 7).add(8).to(torch.uint8).reshape(-1, 2)
        self.register_buffer("packed", q[:, 0] | (q[:, 1] << 4))
        self.register_buffer("scale", scale)

    @property
    def weight(self) -> torch.Tensor:
        q = torch.stack([self.packed & 15, self.packed >> 4], 1).reshape(-1, BLOCK)
        return ((q.float() - 8) * self.scale).reshape(self.out_features, self.in_features)

    def forward(self, x):
        return _FrozenMatmul.apply(x, self)


def quantize_blocks(model) -> None:
    """Replace every nn.Linear inside model.blocks in place. Embeddings, norms, and lm_head stay."""
    for block in model.blocks:
        for name, child in list(block.named_children()):
            if isinstance(child, nn.Linear):
                setattr(block, name, FourBitLinear(child))


class PeakMeter(TorchDispatchMode):
    """Counts bytes of live tensors that are created inside the `with` block.

    This plays the role of torch.cuda.max_memory_allocated() minus what was already there.
    There is no caching allocator here, so there is no counterpart of memory_reserved().
    """

    def __init__(self):
        super().__init__()
        self.live = self.peak = 0
        self._seen = {}

    def _free(self, key, size):
        self._seen.pop(key, None)
        self.live -= size

    def ignore(self, tensors):
        """Do not count storage that existed before the block."""
        for t in tensors:
            s = t.untyped_storage()
            self._seen[s._cdata] = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                s = t.untyped_storage()
                if s._cdata not in self._seen:
                    self._seen[s._cdata] = weakref.finalize(s, self._free, s._cdata, s.nbytes())
                    self.live += s.nbytes()
                    self.peak = max(self.peak, self.live)
        return out
