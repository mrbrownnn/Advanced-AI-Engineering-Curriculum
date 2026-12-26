"""The node limit is a constraint on nodes, not a quota of experts per node."""
import numpy as np
import pytest

import cluster as C
from routing import choose_experts

CL = C.Cluster()
ON = C.experts_on_nodes(CL, C.plain_placement(CL))
SCORES = C.router_scores(300, 0.8, 0)


def nodes_used(chosen):
    return [{e % 64 // 8 for e in row} for row in chosen.tolist()]


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 8])
def test_limit_and_count_hold(limit):
    chosen, allowed = choose_experts(SCORES, ON, 8, limit)
    assert chosen.shape == (300, 8) and all(len(set(r)) == 8 for r in chosen.tolist()), "HINT: k different experts."
    assert (allowed.sum(axis=1) == limit).all(), "HINT: exactly `limit` nodes are allowed per token."
    assert all(allowed[t, n] for t, used in enumerate(nodes_used(chosen)) for n in used), \
        "HINT: an expert outside the allowed nodes was chosen."


def test_no_limit_is_plain_top_k():
    chosen, allowed = choose_experts(SCORES, ON, 8, 8)
    assert allowed.all()
    for t in range(300):
        assert set(chosen[t].tolist()) == set(np.argsort(-SCORES[t])[:8].tolist()), "HINT: nothing is excluded here."


def test_small_case_by_hand():
    # Three nodes with four experts each, k = 4, at most 2 nodes, so q = 2.
    on = np.kron(np.eye(3, dtype=bool), np.ones((1, 4), bool))
    s = np.array([[9.0, 0, 0, 0, 6, 5, 4, 3, 5, 5, -9, -9]])
    # Best two per node: 9, 11, 10. The single best expert sits on the node that loses.
    chosen, allowed = choose_experts(s, on, 4, 2)
    assert allowed.tolist() == [[False, True, True]], "HINT: a node's value is the sum of its q best scores."
    assert sorted(chosen[0].tolist()) == [4, 5, 8, 9], "HINT: after the nodes are fixed, take the k best on them."
    s[0, 8:] = [8, 8, -9, -9]
    chosen, allowed = choose_experts(s, on, 4, 2)
    assert sorted(chosen[0].tolist()) == [4, 5, 8, 9]
    s[0, 8:] = [8, 1, -9, -9]
    s[0, 4:8] = [6, 5, 4, 3]
    s[0, 0] = 1
    chosen, _ = choose_experts(s, on, 4, 2)
    assert sorted(chosen[0].tolist()) == [4, 5, 6, 8], "HINT: an allowed node may give more than q experts, or fewer."


def test_copies_on_several_nodes():
    placement = C.plain_placement(CL)
    placement[0] = [0, 8, 16]
    on = C.experts_on_nodes(CL, placement)
    s = np.full((1, 256), -5.0)
    s[0, 0] = 50
    chosen, allowed = choose_experts(s, on, 8, 2)
    assert allowed[0, :3].sum() == 2 and 0 in chosen[0], "HINT: a copied expert counts for every node that holds it."


def test_too_few_experts_is_an_error():
    with pytest.raises(ValueError):
        print("HINT: one node cannot supply 5 experts here.", choose_experts(np.zeros((1, 8)), np.eye(2, 8, dtype=bool), 8, 1))
