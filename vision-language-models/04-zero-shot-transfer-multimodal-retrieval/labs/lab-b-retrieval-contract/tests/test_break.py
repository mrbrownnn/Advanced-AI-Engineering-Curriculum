"""BREAK: starter/bugged_search.py returns ten ranked results for every query. They are not all right.

These tests do not use your retrieval.py. Measure first, then repair the file in place.
"""
import numpy as np
import pytest

from bugged_search import ShardedIndex, recall_at_k

HINT = ("HINT: search the corpus with its own vectors. Each item should find itself. Plot the misses against the "
        "position of the item in the corpus, and repeat with another shard size.")


def corpus(n, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, 16))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("n, size", [(600, 300), (1000, 300), (1000, 1000), (70, 32), (9, 4)])
def test_search_equals_brute_force(n, size):
    x, q = corpus(n), corpus(40, 1)
    scores, ids = ShardedIndex(x, size).search(q, 5)
    full = q @ x.T
    want = np.argsort(-full, axis=1, kind="stable")[:, :5]
    np.testing.assert_allclose(scores, np.take_along_axis(full, want, axis=1), atol=1e-12)
    assert (ids == want).all(), f"{(ids != want).sum()} of {ids.size} ids are wrong (N = {n}, shard {size}). {HINT}"


def test_every_item_finds_itself():
    x = corpus(1000)
    r = recall_at_k(ShardedIndex(x, 300).search(x, 10)[1], np.arange(1000))
    assert r == 1, f"self-recall is {r:.3f}. {HINT}"


def test_ties_return_the_lower_id():
    x = np.repeat(np.eye(5), 2, axis=0)                    # items 2i and 2i + 1 are equal
    ids = ShardedIndex(x, 3).search(x, 1)[1][:, 0]
    assert (ids == np.arange(10) // 2 * 2).all(), "HINT: a repair must keep the tie rule across shards."
