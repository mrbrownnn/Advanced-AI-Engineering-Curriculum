"""Training-state memory: prediction and inventory (Lesson 19.2): reference."""
from __future__ import annotations

import torch


def trainable_bytes(n: int, *, weight: int, grad: int, master: int, moments: int) -> int:
    return n * (weight + grad + master + moments)


def full_finetune_bytes(psi: int) -> int:
    return trainable_bytes(psi, weight=2, grad=2, master=4, moments=8)


def lora_bytes(psi: int, psi_lora: int) -> int:
    return 2 * psi + trainable_bytes(psi_lora, weight=4, grad=4, master=0, moments=8)


def qlora_bytes(psi_4bit: int, psi_lora: int, *, constants: int = 0, psi_16bit: int = 0) -> int:
    return psi_4bit // 2 + constants + lora_bytes(psi_16bit, psi_lora)


def lora_param_count(shapes, r: int) -> int:
    return sum(r * (d_out + d_in) for d_out, d_in in shapes)


def flop_ratio(shapes, r: int) -> float:
    return lora_param_count(shapes, r) / sum(d_out * d_in for d_out, d_in in shapes)


def inventory(model, optimizer) -> dict[str, int]:
    params = list(model.parameters())
    groups = [("frozen", [p for p in params if not p.requires_grad] + list(model.buffers())),
              ("trainable", [p for p in params if p.requires_grad]),
              ("grad", [p.grad for p in params if p.grad is not None]),
              ("optimizer", [t for state in optimizer.state.values() for t in state.values()
                             if isinstance(t, torch.Tensor)])]
    seen, out = set(), {}
    for group, tensors in groups:
        for t in tensors:
            pointer = t.untyped_storage().data_ptr()
            if pointer in seen:
                continue
            seen.add(pointer)
            key = f"{group}:{str(t.dtype).removeprefix('torch.')}"
            out[key] = out.get(key, 0) + t.numel() * t.element_size()
    return out
