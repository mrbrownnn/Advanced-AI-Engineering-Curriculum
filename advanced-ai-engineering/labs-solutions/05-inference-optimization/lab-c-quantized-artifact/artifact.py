"""Reference: the quantized artifact and its byte accounting (Lesson 5.3).

Bytes are bytes. 1 GB = 1e9 B and 1 GiB = 2**30 B; name the one you use.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

from quantize import fit_group_scales, pack_int4, quantize, expand

MANIFEST_FIELDS = (
    "model_revision", "tokenizer_revision", "tensor_coverage", "encoding", "granularity",
    "calibration", "clipping_and_exceptions", "accumulator_dtype", "packing", "runtime_kernel",
    "supported_shapes", "quality_suite", "numerical_tolerance", "measurement_boundaries")


@dataclass
class Artifact:
    codes: np.ndarray            # 4 bits: uint8 [rows, ceil(cols/2)]; 8 bits: int8 [rows, cols]
    scales: np.ndarray           # float16 [rows, ceil(cols/group)]
    shape: tuple[int, int]
    bits: int
    group: int
    manifest: dict = field(default_factory=dict)


def payload_bytes(n_weights: int, bits: int) -> float:
    return n_weights * bits / 8


def effective_bits(bits: int, meta_bits: float, group: int) -> float:
    return bits + meta_bits / group


def build(w: np.ndarray, bits: int, group: int, manifest: dict | None = None) -> Artifact:
    scales = fit_group_scales(w, bits, group)
    half = 2 ** (bits - 1)
    q = quantize(w, expand(scales, group, w.shape[1]).astype(np.float32), 0, -half, half - 1)
    codes = pack_int4(q) if bits == 4 else q.astype(np.int8)
    return Artifact(codes, scales, tuple(w.shape), bits, group, dict(manifest or {}))


def account(art: Artifact) -> dict[str, float]:
    n = art.shape[0] * art.shape[1]
    payload = payload_bytes(n, art.bits)
    total = art.codes.nbytes + art.scales.nbytes
    return {"payload": payload, "padding": art.codes.nbytes - payload, "metadata": art.scales.nbytes,
            "total": total, "effective_bits": 8 * total / n}


def manifest_gaps(manifest: dict) -> list[str]:
    return [f for f in MANIFEST_FIELDS if not str(manifest.get(f) or "").strip()]


# --- provided: file format ----------------------------------------------------
ALIGN = 4096


def write_artifact(art: Artifact, path: pathlib.Path) -> int:
    """Provided. One file: JSON header, then codes and scales, each aligned to 4096 B.
    Returns the file size in bytes."""
    header = json.dumps({"shape": art.shape, "bits": art.bits, "group": art.group, "manifest": art.manifest}).encode()
    blob = len(header).to_bytes(8, "little") + header
    for tensor in (art.codes, art.scales):
        blob += b"\0" * (-len(blob) % ALIGN) + tensor.tobytes()
    pathlib.Path(path).write_bytes(blob)
    return len(blob)
