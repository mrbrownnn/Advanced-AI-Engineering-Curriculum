"""Rank mesh and communication costs (Lessons 26.3 and 26.4). You write the TODOs.

Seconds, bytes, and bytes per second.
"""
from __future__ import annotations


def axis_groups(axes: list[tuple[str, int]], name: str) -> list[list[int]]:
    """All process groups along one axis of the mesh.

    axes: (name, size), outermost first. Ranks 0, 1, 2, ... fill the mesh with the LAST axis
    changing fastest. A group is the ranks that differ only in their coordinate on `name`.
    Each group is sorted, and groups are sorted by their first rank.
    """
    names = [n for n, _ in axes]
    sizes = [s for _, s in axes]
    i = names.index(name)
    stride = world = 1
    for s in sizes[i + 1:]:
        stride *= s
    for s in sizes:
        world *= s
    return [[r + k * stride for k in range(sizes[i])] for r in range(world) if (r // stride) % sizes[i] == 0]


def crosses_nodes(groups: list[list[int]], per_node: int) -> bool:
    """True if any group has ranks on two nodes. Ranks 0..per_node-1 are on node 0, and so on."""
    return any(len({r // per_node for r in g}) > 1 for g in groups)


def allreduce_seconds(size: float, n: int, alpha: float, bandwidth: float) -> float:
    """Ring all-reduce of `size` bytes: T = alpha k + V / B. One rank needs no communication.

    It is a reduce-scatter and then an all-gather. Each takes n - 1 steps of size / n bytes.
    """
    steps = 2 * (n - 1)
    return alpha * steps + steps * size / n / bandwidth


def cp_ring_seconds(n: int, block_compute: float, block_transfer: float) -> float:
    """Context parallelism with a K/V ring over n ranks.

    Each rank attends to n blocks, one at a time. While it works on a block it receives the next.
    """
    return (n - 1) * max(block_compute, block_transfer) + block_compute


def cp_gather_seconds(n: int, block_compute: float, block_transfer: float) -> float:
    """Context parallelism that gathers all K/V blocks (ring all-gather) before any attention."""
    return (n - 1) * block_transfer + n * block_compute


def expert_seconds(tokens_per_expert: list[int], ranks: int, per_token: float) -> tuple[float, float]:
    """(time of the slowest rank, mean time over ranks) for one expert-parallel layer.

    Experts are placed in contiguous equal blocks: with 8 experts on 4 ranks, rank 0 has 0 and 1.
    """
    k = len(tokens_per_expert) // ranks
    load = [sum(tokens_per_expert[r * k:(r + 1) * k]) * per_token for r in range(ranks)]
    return max(load), sum(load) / ranks
