"""Reference: one decode step of the MoE candidate, and the term that binds it."""
from __future__ import annotations

import numpy as np

TERMS = ("base", "expert", "inter", "intra")


def expert_seconds(cluster, calls: np.ndarray, expert_params: int, weight_bytes: float) -> float:
    flops = calls.sum(axis=1) * 2 * expert_params / cluster.flops_per_s
    reads = (calls > 0).sum(axis=1) * expert_params * weight_bytes / cluster.hbm_bytes_per_s
    return float(np.maximum(flops, reads).max())


def _sides(per_layer):
    return per_layer["base"] + per_layer["expert"], per_layer["inter"] + per_layer["intra"]


def step_seconds(per_layer: dict[str, float], outside_s: float, layers: int, overlap: bool) -> float:
    compute, network = _sides(per_layer)
    return outside_s + layers * (max(compute, network) if overlap else compute + network)


def binding_term(per_layer: dict[str, float]) -> str:
    return max(TERMS, key=per_layer.__getitem__)


def network_bound(per_layer: dict[str, float]) -> bool:
    compute, network = _sides(per_layer)
    return network > compute
