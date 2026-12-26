"""LoRA from scratch (Lesson 19.3): reference."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from lowbit import FourBitLinear


def lora_scaling(alpha: float, r: int, rslora: bool = False) -> float:
    if r < 1:
        raise ValueError("rank must be at least 1")
    return alpha / math.sqrt(r) if rslora else alpha / r


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int, alpha: float, rslora: bool = False):
        super().__init__()
        self.scaling = lora_scaling(alpha, r, rslora)
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if self.merged:
            return y
        update = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return y + update.to(y.dtype)

    def delta_weight(self):
        return (self.lora_B @ self.lora_A) * self.scaling

    @torch.no_grad()
    def _shift(self, sign):
        if not isinstance(self.base, nn.Linear):
            raise TypeError("cannot merge into a quantized base")
        w = self.base.weight
        w.copy_(w.float() + sign * self.delta_weight())
        self.merged = sign > 0

    def merge(self):
        if not self.merged:
            self._shift(+1)

    def unmerge(self):
        if self.merged:
            self._shift(-1)


def apply_lora(model: nn.Module, targets, r: int, alpha: float, rslora: bool = False) -> list[str]:
    model.requires_grad_(False)
    found = [n for n, m in model.named_modules()
             if n.split(".")[-1] in targets and isinstance(m, (nn.Linear, FourBitLinear))]
    missing = set(targets) - {n.split(".")[-1] for n in found}
    if missing:
        raise ValueError(f"targets matched no layer: {sorted(missing)}")
    for name in found:
        parent, _, leaf = name.rpartition(".")
        owner = model.get_submodule(parent)
        setattr(owner, leaf, LoRALinear(getattr(owner, leaf), r, alpha, rslora))
    return sorted(found)
