"""Provided. The synthetic model and plan. Bytes are decimal (1 GB = 1e9)."""
from __future__ import annotations

from dataclasses import dataclass

GB = 1e9
STRATEGIES = ("ddp", "zero1", "zero2", "zero3")
POLICIES = ("none", "selective", "full")


@dataclass(frozen=True)
class Model:
    """A GPT-style decoder. Embeddings and the output head are left out."""
    layers: int = 24
    h: int = 3072
    heads: int = 24

    def layer_shapes(self, tp: int = 1) -> list[tuple[int, ...]]:
        """Parameter shapes of one layer on one tensor-parallel rank."""
        h = self.h
        return [(h, 3 * h // tp), (h, h // tp), (4 * h // tp, h), (h, 4 * h // tp), (h,), (h,)]


@dataclass(frozen=True)
class Plan:
    strategy: str = "zero3"
    api: str = "fsdp2"                    # "fsdp1" or "fsdp2"; only used by zero3
    n: int = 64                           # data-parallel ranks
    groups: tuple[int, ...] = (1,) * 24   # layers in each wrap group, in forward order
    seq: int = 4096
    batch: int = 1                        # sequences per microbatch
    tp: int = 1                           # TP+SP degree
    policy: str = "none"                  # what the forward pass keeps
    in_flight: int = 1                    # microbatches whose activations are alive together
    workspace: float = 0.8 * GB           # kernel workspace + allocator reserve allowance


@dataclass(frozen=True)
class Event:
    op: str             # "alloc" or "free"
    id: str             # unique while alive; an id may be reused after it is freed
    tag: str            # persistent, activation, recompute, gather, gradient, workspace
    bytes: float        # 0 for "free"
