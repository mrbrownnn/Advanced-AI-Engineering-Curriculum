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
    h = hashlib.sha256()
    for p in parts:
        h.update(len(p).to_bytes(8, "big"))
        h.update(p)
    return h.hexdigest()


def _encode(contract: dict, fields) -> bytes:
    """Deterministic bytes of the named contract fields; dict order must not matter."""
    return json.dumps({f: contract[f] for f in fields}, sort_keys=True).encode()


def processor_key(media: bytes, contract: dict) -> str:
    """Key for processed media tensors. Depends on the bytes and PROCESSOR_FIELDS only.

    A missing field raises KeyError. Fields that cannot change the tensors are ignored.
    """
    return _framed_hash(b"processor", media, _encode(contract, PROCESSOR_FIELDS))


def encoder_key(media: bytes, contract: dict) -> str:
    """Key for projected embeddings. Depends on the bytes and every CONTRACT_FIELDS entry."""
    return _framed_hash(b"encoder", media, _encode(contract, CONTRACT_FIELDS))


def prefix_block_keys(token_ids: list[int], items: list[dict], block_size: int,
                      contract: dict) -> list[str]:
    """Chained keys for the FULL blocks of a prompt (Module 03 prefix caching).

    items: [{"media": bytes, "offset": int, "length": int}]; positions
    offset..offset+length-1 are placeholder ids. Key k covers block k and all blocks
    before it. A block's key binds: the previous key, its token ids, and, for every item
    whose placeholders overlap the block, that item's encoder_key and offset.
    The first block also binds model, adapter, position_semantics and tenant.
    """
    parent = _framed_hash(b"prefix", _encode(contract, ("model", "adapter", "position_semantics", "tenant")))
    keys = []
    for start in range(0, len(token_ids) - block_size + 1, block_size):
        end = start + block_size
        parts = [parent.encode(), json.dumps(token_ids[start:end]).encode()]
        for item in items:
            if item["offset"] < end and item["offset"] + item["length"] > start:
                parts.append(f'{encoder_key(item["media"], contract)}@{item["offset"]}'.encode())
        parent = _framed_hash(*parts)
        keys.append(parent)
    return keys
