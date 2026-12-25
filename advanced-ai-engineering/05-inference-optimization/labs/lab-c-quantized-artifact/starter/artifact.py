"""The quantized artifact and its byte accounting (Lesson 5.3). You write the TODOs.

Bytes are bytes. 1 GB = 1e9 B and 1 GiB = 2**30 B; name the one you use.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field

import numpy as np

from quantize import fit_group_scales, pack_int4, quantize, expand  # noqa: F401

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
    """Nominal packed payload in bytes."""
    raise NotImplementedError("HINT: bits to bytes.")


def effective_bits(bits: int, meta_bits: float, group: int) -> float:
    """Bits per weight when each full group of `group` weights shares meta_bits."""
    raise NotImplementedError("HINT: spread the metadata over the weights that share it.")


def build(w: np.ndarray, bits: int, group: int, manifest: dict | None = None) -> Artifact:
    """Symmetric artifact for w. bits is 4 or 8. Codes use the full signed range of
    the bit width, with the float16 scales from fit_group_scales."""
    raise NotImplementedError("HINT: fit, expand, quantize, then store the codes in the dtype Artifact names.")


def account(art: Artifact) -> dict[str, float]:
    """Byte ledger of the tensors in memory. Keys:

    payload    nominal bytes: weights * bits / 8
    padding    code bytes held beyond the payload (odd rows of INT4)
    metadata   bytes of all scales
    total      sum of the three, equal to codes.nbytes + scales.nbytes
    effective_bits   total bits per logical weight
    """
    raise NotImplementedError("HINT: short last groups still carry a full scale.")


def manifest_gaps(manifest: dict) -> list[str]:
    """Names from MANIFEST_FIELDS that are absent, None or blank, in that order.

    The string "unknown" is allowed: it is an honest answer, not a gap.
    """
    raise NotImplementedError("HINT: what is the difference between 'unknown' and an empty cell?")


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
