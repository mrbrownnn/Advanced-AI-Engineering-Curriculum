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
    raise NotImplementedError("HINT: how far apart are two ranks that are neighbours on this axis? That is the stride.")


def crosses_nodes(groups: list[list[int]], per_node: int) -> bool:
    """True if any group has ranks on two nodes. Ranks 0..per_node-1 are on node 0, and so on."""
    raise NotImplementedError("HINT: which node does a rank live on?")


def allreduce_seconds(size: float, n: int, alpha: float, bandwidth: float) -> float:
    """Ring all-reduce of `size` bytes: T = alpha k + V / B. One rank needs no communication.

    It is a reduce-scatter and then an all-gather. Each takes n - 1 steps of size / n bytes.
    """
    raise NotImplementedError("HINT: count the steps k and the bytes V that one rank sends, then use the first-order model.")


def cp_ring_seconds(n: int, block_compute: float, block_transfer: float) -> float:
    """Context parallelism with a K/V ring over n ranks.

    Each rank attends to n blocks, one at a time. While it works on a block it receives the next.
    """
    raise NotImplementedError("HINT: draw three ranks. How many transfers are needed, and what does each one overlap with?")


def cp_gather_seconds(n: int, block_compute: float, block_transfer: float) -> float:
    """Context parallelism that gathers all K/V blocks (ring all-gather) before any attention."""
    raise NotImplementedError("HINT: the same transfers and the same compute, but in what order?")


def expert_seconds(tokens_per_expert: list[int], ranks: int, per_token: float) -> tuple[float, float]:
    """(time of the slowest rank, mean time over ranks) for one expert-parallel layer.

    Experts are placed in contiguous equal blocks: with 8 experts on 4 ranks, rank 0 has 0 and 1.
    """
    raise NotImplementedError("HINT: the combine step waits for every rank. What decides when it can start?")
