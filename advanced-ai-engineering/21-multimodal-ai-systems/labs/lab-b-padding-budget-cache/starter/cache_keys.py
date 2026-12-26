"""Cache identity for the three multimodal caches (Lesson 21.3).

A "contract" is a dict with every field in CONTRACT_FIELDS. Values are JSON-serialisable.
All keys are hex strings and must be stable across processes (no built-in hash()).
"""
from __future__ import annotations

import hashlib
import json

CONTRACT_FIELDS = ("processor_config", "processor_code_version", "encoder_weights", "model",
                   "adapter", "position_semantics", "tenant", "output_shape")
# What changes the processed tensors (the processor runs before any model weights).
PROCESSOR_FIELDS = ("processor_config", "processor_code_version", "tenant")


def _framed_hash(*parts: bytes) -> str:
    """SHA-256 over the parts, such that different splits of the same bytes give different keys."""
    raise NotImplementedError("HINT: Can two different field splits produce the same byte stream?")


def _encode(contract: dict, fields) -> bytes:
    """Deterministic bytes of the named contract fields; dict order must not matter."""
    raise NotImplementedError("HINT: Serialise deterministically.")


def processor_key(media: bytes, contract: dict) -> str:
    """Key for processed media tensors. Depends on the bytes and PROCESSOR_FIELDS only.

    A missing field raises KeyError. Fields that cannot change the tensors are ignored.
    """
    raise NotImplementedError("HINT: Which fields can change the processed tensors?")


def encoder_key(media: bytes, contract: dict) -> str:
    """Key for projected embeddings. Depends on the bytes and every CONTRACT_FIELDS entry."""
    raise NotImplementedError("HINT: Two byte-identical images can need different embeddings. Why?")


def prefix_block_keys(token_ids: list[int], items: list[dict], block_size: int,
                      contract: dict) -> list[str]:
    """Chained keys for the FULL blocks of a prompt (Module 03 prefix caching).

    items: [{"media": bytes, "offset": int, "length": int}]; positions
    offset..offset+length-1 are placeholder ids. Key k covers block k and all blocks
    before it. A block's key binds: the previous key, its token ids, and, for every item
    whose placeholders overlap the block, that item's encoder_key and offset.
    The first block also binds model, adapter, position_semantics and tenant.
    """
    raise NotImplementedError("HINT: Placeholder ids are the same for every image. What tells two images apart?")
