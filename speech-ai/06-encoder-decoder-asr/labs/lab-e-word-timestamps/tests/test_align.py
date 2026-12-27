"""Normalization, median filter, DTW and forced alignment."""
from itertools import combinations

import numpy as np
import pytest

from align import attention_starts, dtw_path, forced_starts, median_filter, normalize

ATT = np.array([[0.7, 0.6, 0.1, 0.0], [0.1, 0.2, 0.8, 0.9]])


def test_normalize_worked_example():
    assert np.allclose(normalize(ATT), [[1, 1, -1, -1], [-1, -1, 1, 1]]), \
        "HINT: Lesson 6.4 normalizes each position across the tokens."
    assert np.array_equal(normalize(np.array([[0.2, 1.0], [0.2, 0.0]])), [[0, 1], [0, -1]]), \
        "HINT: equal weights at a position carry no information; they must not become NaN."


def test_median_filter():
    x = np.array([[0, 0, 9, 0, 0, 0, 5, 5.0], [1, 2, 3, 4, 5, 6, 7, 8]])
    y = median_filter(x, 3)
    assert np.array_equal(y[0], [0, 0, 0, 0, 0, 0, 5, 5]), "HINT: one row, along time. A lone spike disappears."
    assert np.array_equal(y[1], [2, 2, 3, 4, 5, 6, 7, 7]), "HINT: reflect at the ends without repeating the edge value."
    assert np.array_equal(median_filter(x, 1), x)
    with pytest.raises(ValueError):
        median_filter(x, 4)


def test_dtw_worked_example():
    assert dtw_path(-normalize(ATT)) == [(0, 0), (0, 1), (1, 2), (1, 3)], "HINT: Lesson 6.4, worked example 2."
    assert np.allclose(attention_starts([ATT], 1), [0.0, 0.04]), "HINT: position 2 is 0.04 s."


def all_paths(n, m):
    def go(i, j):
        if (i, j) == (n - 1, m - 1):
            yield [(i, j)]
        for a, b in ((i + 1, j + 1), (i + 1, j), (i, j + 1)):
            if a < n and b < m:
                for rest in go(a, b):
                    yield [(i, j)] + rest
    return go(0, 0)


def test_dtw_is_optimal():
    rng = np.random.default_rng(0)
    for shape in ((3, 5), (4, 4), (5, 3), (1, 4), (4, 1)):
        for _ in range(5):
            c = rng.normal(size=shape)
            path = dtw_path(c)
            assert path[0] == (0, 0) and path[-1] == (shape[0] - 1, shape[1] - 1), "HINT: both ends are fixed."
            assert all((b[0] - a[0], b[1] - a[1]) in ((1, 1), (1, 0), (0, 1)) for a, b in zip(path, path[1:]))
            best = min(sum(c[x] for x in p) for p in all_paths(*shape))
            assert sum(c[x] for x in path) == pytest.approx(best), "HINT: a cheaper path exists. Check the three moves."


def test_dtw_ties_go_right():
    assert dtw_path(np.zeros((2, 3))) == [(0, 0), (1, 0), (1, 1), (1, 2)], \
        "HINT: on a tie the walk back moves along the same token."
    assert dtw_path(np.array([[5.0, -3.0], [-3.0, 0.0]])) == [(0, 0), (1, 0), (1, 1)], \
        "HINT: down must be strictly cheaper than right."


def test_heads_are_normalized_before_the_average():
    loud = 100 * np.array([[0.5, 0.5, 0.5, 0.49], [0.49, 0.5, 0.5, 0.5]])
    assert np.allclose(attention_starts([ATT, ATT, loud], 1), [0, 0.04]), \
        "HINT: a head with large numbers must not outvote the others."


def probs(best, labels=4, p=0.9):
    x = np.full((len(best), labels), (1 - p) / (labels - 1))
    x[np.arange(len(best)), best] = p
    return np.log(x)


def test_forced_alignment_by_hand():
    assert np.allclose(forced_starts(probs([0, 0, 1, 1, 0, 2, 3, 3, 0]), [1, 2, 3]), [0.04, 0.10, 0.12]), \
        "HINT: the start is the first frame in the token's state."
    assert np.allclose(forced_starts(probs([1, 2]), [1, 2]), [0, 0.02]), "HINT: blanks are optional between different tokens."


def test_forced_alignment_repeated_token_needs_a_blank():
    assert np.allclose(forced_starts(probs([1, 1, 0, 1]), [1, 1]), [0, 0.06])
    starts = forced_starts(probs([1, 1, 1, 1]), [1, 1])
    assert starts[1] - starts[0] >= 0.04 - 1e-9, "HINT: without a blank, two equal tokens would merge into one."
    with pytest.raises(ValueError):
        forced_starts(probs([1, 1]), [1, 1])


def test_forced_alignment_is_optimal():
    rng = np.random.default_rng(3)
    for tokens in ([1, 2], [1, 1], [2, 1, 2]):
        for _ in range(5):
            lp = np.log(rng.dirichlet(np.ones(3), 6))
            states = [0] + [s for t in tokens for s in (t, 0)]
            best = (-np.inf, None)
            # A path is fixed by the first frames of all states; skipped blanks take no frame.
            n = len(states)
            for drop in range(2 ** (len(tokens) + 1)):
                seq = [k for k in range(n) if k % 2 or not drop >> (k // 2) & 1]
                if any(b - a == 2 and states[a] == states[b] for a, b in zip(seq, seq[1:])):
                    continue
                for cut in combinations(range(1, 6), len(seq) - 1):
                    b = (0, *cut, 6)
                    score = sum(lp[b[i]:b[i + 1], states[k]].sum() for i, k in enumerate(seq))
                    if score > best[0]:
                        best = (score, [b[i] for i, k in enumerate(seq) if k % 2])
            assert np.allclose(forced_starts(lp, tokens) * 50, best[1]), "HINT: compare with every possible path."
