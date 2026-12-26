"""Provided. Synthetic two-tier cluster, model sizes, expert popularity and expert serving.

Every device number here is an ASSUMED INPUT, not a measurement. Model sizes are the
DeepSeek-V3 fields of the module README (Lessons 24.2 and 24.4) and the Lab A parameter counts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WIDTH = 7168                 # hidden size
EXPERTS, TOP_K = 256, 8      # routed experts per layer, selected per token
MOE_LAYERS, DENSE_LAYERS = 58, 3
EXPERT_PARAMS = 3 * 7168 * 2048
ATTENTION_PARAMS = 187_107_328          # per layer, Lab A
DENSE_MLP_PARAMS = 3 * 7168 * 18432     # per dense layer
HEAD_PARAMS = 129_280 * 7168
KV_BYTES_PER_LAYER = (512 + 64) * 2     # per retained token
WEIGHT_BYTES = 1                        # per parameter (FP8)
DISPATCH_BYTES, COMBINE_BYTES = 1, 2    # per element
CONTEXT = 4096                          # retained tokens per sequence, this lab's choice


@dataclass(frozen=True)
class Cluster:
    nodes: int = 8
    gpus_per_node: int = 8
    inter_bytes_per_s: float = 40e9     # per GPU, each direction, between nodes
    intra_bytes_per_s: float = 160e9    # per GPU, each direction, inside a node
    flops_per_s: float = 0.8e15         # per GPU
    hbm_bytes_per_s: float = 3e12       # per GPU

    @property
    def devices(self) -> int:
        return self.nodes * self.gpus_per_node

    def node_of(self, device):
        return device // self.gpus_per_node


def router_scores(tokens: int, skew: float, layer: int, batch: int = 0, experts: int = EXPERTS) -> np.ndarray:
    """[tokens, experts]. Higher is better. The popularity order depends on the layer only;
    the noise also depends on `batch`, so another batch is a fresh sample of the same traffic.
    skew 0 is uniform; the r-th most popular expert has weight r ** -skew."""
    rank = np.random.default_rng((layer, 1)).permutation(experts) + 1
    noise = np.random.default_rng((layer, 2, batch)).gumbel(size=(tokens, experts))
    return -skew * np.log(rank) + noise


def plain_placement(cluster: Cluster, experts: int = EXPERTS) -> list[list[int]]:
    """placement[e] is the list of devices that hold expert e. One copy each, round robin."""
    return [[e % cluster.devices] for e in range(experts)]


def experts_on_nodes(cluster: Cluster, placement) -> np.ndarray:
    """[nodes, experts] bool: does the node hold a copy of the expert?"""
    out = np.zeros((cluster.nodes, len(placement)), bool)
    for e, devices in enumerate(placement):
        for d in devices:
            out[cluster.node_of(d), e] = True
    return out


def serving_devices(cluster: Cluster, placement, chosen: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """[tokens, k] device that runs each selected expert. Copies on allowed nodes take turns."""
    out = np.empty(chosen.shape, int)
    for t, row in enumerate(chosen):
        for j, e in enumerate(row):
            copies = [d for d in placement[e] if allowed[t, cluster.node_of(d)]]
            out[t, j] = copies[(t // cluster.devices + t) % len(copies)]
    return out


def base_layer_seconds(cluster: Cluster, tokens: int, dense: bool = False) -> float:
    """Attention, KV reads and the local MLP (shared expert or dense) on one GPU, Roofline bound.

    Attention FLOPs over the context are left out: this lab does not model the MLA kernel."""
    params = ATTENTION_PARAMS + (DENSE_MLP_PARAMS if dense else EXPERT_PARAMS)
    bytes_read = params * WEIGHT_BYTES + tokens * CONTEXT * KV_BYTES_PER_LAYER
    return max(bytes_read / cluster.hbm_bytes_per_s, 2 * params * tokens / cluster.flops_per_s)


def outside_moe_seconds(cluster: Cluster, tokens: int) -> float:
    """The dense layers and the LM head, per decode step."""
    head = max(HEAD_PARAMS * 2 / cluster.hbm_bytes_per_s, 2 * HEAD_PARAMS * tokens / cluster.flops_per_s)
    return DENSE_LAYERS * base_layer_seconds(cluster, tokens, dense=True) + head


def dense_tpot(cluster: Cluster, tokens: int) -> float:
    """Dense GQA candidate (Qwen2.5-72B manifest) on one 8-GPU node, `tokens` sequences per GPU.
    The Lesson 24.1 step bound. Tensor-parallel communication is NOT included."""
    batch, gpus = 8 * tokens, 8
    bytes_read = 145_412_407_296 + batch * CONTEXT * 327_680
    flops = batch * (142_916_714_496 + 4 * 8192 * CONTEXT * 80)
    return max(bytes_read / (gpus * cluster.hbm_bytes_per_s), flops / (gpus * cluster.flops_per_s))
