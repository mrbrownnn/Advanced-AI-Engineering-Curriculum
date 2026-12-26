import pytest
from hypothesis import given, strategies as st

from topology import (allreduce_seconds, axis_groups, cp_gather_seconds, cp_ring_seconds, crosses_nodes,
                      expert_seconds)

HMESH = "HINT: write the coordinates of ranks 0 to 7 for a 2 x 2 x 2 mesh, last axis fastest."
MESH = [("dp", 2), ("pp", 3), ("tp", 4)]


def test_groups_of_a_small_mesh():
    assert axis_groups(MESH, "tp")[:2] == [[0, 1, 2, 3], [4, 5, 6, 7]], HMESH
    assert axis_groups(MESH, "pp")[:2] == [[0, 4, 8], [1, 5, 9]], HMESH
    assert axis_groups(MESH, "dp")[-1] == [11, 23], HMESH


@given(st.lists(st.integers(1, 4), min_size=3, max_size=5))
def test_every_axis_partitions_the_world(sizes):
    axes = [(str(i), s) for i, s in enumerate(sizes)]
    world = 1
    for s in sizes:
        world *= s
    for name, s in axes:
        groups = axis_groups(axes, name)
        assert sorted(r for g in groups for r in g) == list(range(world)), "HINT: each rank is in one group per axis."
        assert all(len(g) == s for g in groups) and groups == sorted(groups), HMESH


def test_two_axes_share_at_most_one_rank():
    for a in axis_groups(MESH, "dp"):
        for b in axis_groups(MESH, "pp"):
            assert len(set(a) & set(b)) == 1 or not set(a) & set(b), HMESH


def test_node_crossing():
    axes = [("dp", 8), ("tp", 8)]
    assert not crosses_nodes(axis_groups(axes, "tp"), 8), "HINT: adjacent ranks share a node."
    assert crosses_nodes(axis_groups(axes, "dp"), 8), "HINT: a stride of 8 leaves the node."
    assert crosses_nodes([[0, 1], [7, 8]], 8), "HINT: one crossing group is enough."


def test_ring_allreduce():
    assert allreduce_seconds(8e9, 8, 0.0, 1e9) == pytest.approx(14.0), "HINT: Lesson 26.1: 1.75 S for 8 ranks."
    assert allreduce_seconds(0.0, 8, 1.0, 1e9) == pytest.approx(14.0), "HINT: count the steps of both halves."
    assert allreduce_seconds(5e9, 1, 1.0, 1e9) == 0, "HINT: one rank has nobody to talk to."


def test_context_parallel_designs():
    assert cp_ring_seconds(4, 10, 3) == 40, "HINT: transfers that are shorter than a block are hidden."
    assert cp_ring_seconds(4, 10, 15) == 55, "HINT: three transfers for four blocks. The last block hides nothing."
    assert cp_gather_seconds(4, 10, 3) == 49, "HINT: here nothing overlaps."
    assert cp_ring_seconds(1, 10, 3) == cp_gather_seconds(1, 10, 3) == 10, "HINT: one rank, no transfer."


def test_expert_skew():
    assert expert_seconds([5, 1, 1, 1], 2, 2.0) == (12, 8), "HINT: add the load per rank, then ask who is last."
    slow, mean = expert_seconds([4] * 8, 4, 0.5)
    assert slow == mean == 4, "HINT: without skew every rank finishes together."
