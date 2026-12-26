"""Reference: from model fields to pages, blocks and a concurrency number (Lesson 24.2)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageSpec:
    num_kv_heads: int
    head_size: int
    head_size_v: int
    dtype_bytes: int
    block_size: int
    alignment: int = 1


def local_kv_heads(total: int, tp: int) -> int:
    if (total % tp if total >= tp else tp % total):
        raise ValueError(f"{total} KV heads can be neither split nor copied evenly over {tp} ranks")
    return max(1, total // tp)


def uniform_spec(model: dict, tp: int, block_size: int, dtype_bytes: int = 2) -> PageSpec:
    if "kv_lora_rank" in model:
        raise ValueError("this model caches a latent, not per-head K and V")
    return PageSpec(local_kv_heads(model["num_kv_heads"], tp), model["head_dim"], model["head_dim"], dtype_bytes, block_size)


def latent_spec(model: dict, block_size: int, dtype_bytes: int = 2, alignment: int = 1) -> PageSpec:
    if "kv_lora_rank" not in model:
        raise ValueError("this model has no latent state")
    return PageSpec(1, model["kv_lora_rank"] + model["qk_rope_head_dim"], 0, dtype_bytes, block_size, alignment)


def page_bytes(spec: PageSpec) -> int:
    raw = spec.num_kv_heads * spec.block_size * (spec.head_size + spec.head_size_v) * spec.dtype_bytes
    return -(-raw // spec.alignment) * spec.alignment


def block_bytes(spec: PageSpec, layers: int) -> int:
    return layers * page_bytes(spec)


def num_blocks(available_bytes: int, bytes_per_block: int) -> int:
    return max(0, available_bytes // bytes_per_block)


def max_concurrency(blocks: int, block_size: int, max_model_len: int) -> float:
    return blocks / -(-max_model_len // block_size)


def achieved_concurrency(blocks: int, block_size: int, lengths: list[int]) -> int:
    for count, length in enumerate(lengths):
        blocks -= -(-length // block_size)
        if blocks < 0:
            return count
    return len(lengths)


def reconcile(planned_bytes: int, measured_bytes: int, bytes_per_block: int, reported_blocks: int) -> dict[str, int]:
    predicted, informed = (num_blocks(b, bytes_per_block) for b in (planned_bytes, measured_bytes))
    return {"predicted": predicted, "memory": predicted - informed, "unexplained": informed - reported_blocks}
