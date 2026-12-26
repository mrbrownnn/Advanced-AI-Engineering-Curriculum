"""Lab B: filtering policies against exact filtered ground truth."""
import numpy as np
import pytest

from filtered import ann_recall, exact_filtered, filtered_search
from helpers import brute, world
from hnswgraph import allowed_nodes

K = 10
HG = "HINT: re-read the Lesson 9.3 fallback diagram: at most k allowed -> exact; limit hit or too few hits -> exact."


def cases(sel, corr, n=15):
    g, X, qs = world()
    return [(g, X, q, allowed_nodes(X, q, sel, corr, i)) for i, q in enumerate(qs[:n])]


def test_exact_filtered():
    for g, X, q, a in cases(0.05, "random"):
        e = exact_filtered(g, q, K, a)
        assert e.ids == brute(X, q, K, a), "HINT: score every allowed node, nothing else."
        assert e.work == len(a) and not e.fallback, "HINT: an exact scan costs one evaluation per allowed node."
    assert exact_filtered(g, q, K, set()).ids == [], "HINT: an empty filter has an empty answer."


def test_ann_recall_definition():
    assert ann_recall([1, 2, 3, 4, 5, 6, 7, 8, 90, 91], list(range(1, 11))) == 0.8, "HINT: Lesson 9.3 set example."
    assert ann_recall([3, 1], [1, 3]) == 1.0, "HINT: order is ignored."
    assert ann_recall([1, 2], [1, 2, 3, 4]) == 0.5, "HINT: divide by |E|, not by what came back."
    assert ann_recall([5], [5]) == 1.0, "HINT: |E| can be smaller than k."
    assert ann_recall([1], []) is None, "HINT: undefined, not 0 or 1."


@pytest.mark.parametrize("policy", ["post", "walk", "guarded"])
def test_no_policy_ever_returns_a_forbidden_node(policy):
    for corr in ("random", "near", "far"):
        for sel in (0.5, 0.05, 0.005):
            for g, X, q, a in cases(sel, corr, 6):
                r = filtered_search(g, q, K, 40, a, policy)
                assert set(r.ids) <= a, "HINT: authorization is an invariant, not a recall trade."
                assert len(r.ids) <= K and len(set(r.ids)) == len(r.ids)
                d = np.linalg.norm(X[r.ids] - q, axis=1) if r.ids else np.zeros(0)
                assert (np.diff(d) >= 0).all(), "HINT: nearest first."


def test_post_filter_comes_back_short_and_walk_does_not():
    post = [filtered_search(g, q, K, 40, a, "post") for g, _, q, a in cases(0.05, "random")]
    walk = [filtered_search(g, q, K, 40, a, "walk") for g, _, q, a in cases(0.05, "random")]
    assert np.mean([len(r.ids) for r in post]) < K / 2, \
        "HINT: about 5% of k * oversample hits survive the filter. Did you filter after the search?"
    assert all(len(r.ids) == K for r in walk), "HINT: let the walk continue until it holds enough allowed nodes."
    assert np.mean([r.work for r in walk]) > np.mean([r.work for r in post]), "HINT: the walk pays with visits."


def test_post_oversample_buys_recall():
    def rec(o):
        return np.mean([ann_recall(filtered_search(g, q, K, 10, a, "post", o).ids, brute(X, q, K, a))
                        for g, X, q, a in cases(0.2, "random")])
    assert rec(16) > rec(1) + 0.3, "HINT: ask the graph for k * oversample hits, with a beam that wide."


def test_guarded_small_filter_scans_directly():
    for g, X, q, a in cases(0.01, "random"):          # 8 allowed nodes, k = 10
        r = filtered_search(g, q, K, 40, a, "guarded")
        assert (r.ids, r.work, r.fallback) == (brute(X, q, K, a), len(a), False), HG
    a = set(range(K))                                  # exactly k allowed nodes
    r = filtered_search(g, q, K, 40, a, "guarded")
    assert (r.work, r.fallback) == (K, False), f"HINT: 'at most k' includes k. {HG}"


def test_guarded_fallback_is_exact_and_charged():
    fell = 0
    for corr in ("random", "far"):
        for g, X, q, a in cases(0.05, corr):
            r = filtered_search(g, q, K, 40, a, "guarded")
            if r.fallback:
                fell += 1
                assert r.ids == brute(X, q, K, a), HG
                assert r.work > len(a) + 10, f"HINT: the abandoned walk still used CPU. {HG}"
                assert r.work <= 2 * len(a) + 2 * g.M + 2, "HINT: the walk may visit about |allowed| + 1 nodes."
    assert fell > 0, HG


def test_guarded_does_not_fall_back_on_an_easy_filter():
    rs = [filtered_search(g, q, K, 20, a, "guarded") for g, _, q, a in cases(0.9, "random")]
    assert not any(r.fallback for r in rs), HG


def test_unknown_policy():
    g, _, qs = world()
    with pytest.raises(ValueError):
        filtered_search(g, qs[0], K, 10, {1}, "magic")
