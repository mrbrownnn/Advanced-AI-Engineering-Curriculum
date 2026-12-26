"""From model fields to pages, blocks and a concurrency number (Lesson 24.2). You write this file.

This follows the pinned path as the README describes it. All sizes are for ONE rank unless stated.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageSpec:
    num_kv_heads: int        # stored on this rank
    head_size: int           # elements
    head_size_v: int         # elements; 0 when there is no separate value state
    dtype_bytes: int
    block_size: int          # token states per page
    alignment: int = 1       # bytes; a page is rounded up to a multiple of this


def local_kv_heads(total: int, tp: int) -> int:
    """KV heads one rank stores under the pinned Qwen2 rule.

    Raise ValueError when the heads can be neither split evenly nor copied evenly.
    """
    raise NotImplementedError("HINT: there are two branches, and they need different divisibility checks.")


def uniform_spec(model: dict, tp: int, block_size: int, dtype_bytes: int = 2) -> PageSpec:
    """Spec for standard attention. Raise ValueError for a model that caches a latent."""
    raise NotImplementedError("HINT: which head count reaches the spec, the total or the local one?")


def latent_spec(model: dict, block_size: int, dtype_bytes: int = 2, alignment: int = 1) -> PageSpec:
    """Spec for MLA. Raise ValueError for a model without a latent."""
    raise NotImplementedError("HINT: the README lists all three size fields for this class.")


def page_bytes(spec: PageSpec) -> int:
    """Bytes of one page of one layer: heads x states x state size, then the alignment."""
    raise NotImplementedError("HINT: round the page, not the state.")


def block_bytes(spec: PageSpec, layers: int) -> int:
    """Bytes one block takes over all layers (one page per layer)."""
    raise NotImplementedError("HINT: a block id is valid in every layer.")


def num_blocks(available_bytes: int, bytes_per_block: int) -> int:
    """Whole blocks that fit."""
    raise NotImplementedError("HINT: whole blocks.")


def max_concurrency(blocks: int, block_size: int, max_model_len: int) -> float:
    """The capacity number: blocks over whole blocks per request at max_model_len. Not rounded."""
    raise NotImplementedError("HINT: a request of 17 tokens with blocks of 16 needs two.")


def achieved_concurrency(blocks: int, block_size: int, lengths: list[int]) -> int:
    """How many requests of these lengths fit at the same time, admitted in order until one does not fit."""
    raise NotImplementedError("HINT: this function has no max_model_len argument. Why not?")


def reconcile(planned_bytes: int, measured_bytes: int, bytes_per_block: int, reported_blocks: int) -> dict[str, int]:
    """Split predicted minus reported blocks into two parts.

    {"predicted": blocks from the planned memory,
     "memory": part explained by planned versus measured KV memory,
     "unexplained": what is left when the measured memory is used}
    predicted - memory - unexplained == reported_blocks.
    """
    raise NotImplementedError("HINT: predict twice, with two memory values and one page size.")
