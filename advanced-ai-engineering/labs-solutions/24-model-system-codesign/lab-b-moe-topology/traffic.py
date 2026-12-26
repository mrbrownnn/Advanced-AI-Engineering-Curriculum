"""Reference: bytes on each link for one MoE layer, and the time they take (Lesson 24.4)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Traffic:
    inter_send: np.ndarray
    inter_recv: np.ndarray
    intra_send: np.ndarray
    intra_recv: np.ndarray


def imbalance(load: np.ndarray) -> float:
    return float(load.max() / load.mean()) if load.sum() else 1.0


def count_copies(cluster, source: np.ndarray, serving: np.ndarray, dedup: bool) -> Traffic:
    n = cluster.devices
    src = np.repeat(source, serving.shape[1])
    dst = serving.ravel()
    remote = cluster.node_of(src) != cluster.node_of(dst)
    if dedup:
        relay = cluster.node_of(dst) * cluster.gpus_per_node + src % cluster.gpus_per_node
        token = np.repeat(np.arange(len(source)), serving.shape[1])
        slow = np.unique(np.stack([token[remote], src[remote], relay[remote]]), axis=1)[1:]
        first_hop = np.where(remote, relay, src)
        fast = np.stack([first_hop, dst])
    else:
        slow = np.stack([src[remote], dst[remote]])
        fast = np.stack([src[~remote], dst[~remote]])
    fast = fast[:, fast[0] != fast[1]]
    return Traffic(*(np.bincount(x, minlength=n) for x in (slow[0], slow[1], fast[0], fast[1])))


def layer_seconds(cluster, traffic: Traffic, width: int, dispatch_bytes: float, combine_bytes: float) -> dict[str, float]:
    per_copy = width * (dispatch_bytes + combine_bytes)
    # Combine swaps send and receive, so the busier direction is the same in both phases.
    return {"inter": max(traffic.inter_send.max(), traffic.inter_recv.max()) * per_copy / cluster.inter_bytes_per_s,
            "intra": max(traffic.intra_send.max(), traffic.intra_recv.max()) * per_copy / cluster.intra_bytes_per_s}


def screen_seconds(tokens: int, k: int, width: int, element_bytes: float, bytes_per_s: float,
                   gamma: float = 1.0) -> float:
    return gamma * tokens * k * width * element_bytes / bytes_per_s


def threshold_bandwidth(tokens: int, k: int, width: int, element_bytes: float, layers: int,
                        compute_s: float, gamma: float = 1.0) -> float:
    return layers * screen_seconds(tokens, k, width, element_bytes, 1.0, gamma) / compute_s
