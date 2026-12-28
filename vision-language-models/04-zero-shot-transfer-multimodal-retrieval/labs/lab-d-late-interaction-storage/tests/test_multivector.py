import warnings

import numpy as np
import pytest

from multivector import (index_gib, length_normalized, maxsim, ndcg_at_5, page_bytes, pool_vectors, score_matrix,
                         strip_padding)

Q = np.array([[1., 0], [0, 1]])
D = np.array([[1., 0], [.6, .8], [0, -1]])


def units(n, dim, seed):
    x = np.random.default_rng(seed).normal(size=(n, dim))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_maxsim_worked_examples():
    assert np.isclose(maxsim(Q, D), 1.8), "HINT: Lesson 4.6: 1 for the first query token, 0.8 for the second."
    twice = np.array([[1., 0], [1, 0]])
    assert maxsim(twice, Q) == 2 and maxsim(Q, twice) == 1, "HINT: swapping the roles changes the axis of the max."
    q, d = np.array([[.6, .8], [1, 0]]), np.array([[0, 1.], [.8, .6]])
    assert np.isclose(maxsim(q, d), 1.76) and np.isclose(maxsim(d, q), 1.76)


def test_maxsim_bounds_and_monotonicity():
    q, d = units(7, 5, 0), units(20, 5, 1)
    assert -7 <= maxsim(q, d) <= 7
    assert all(maxsim(q, d[:n + 1]) >= maxsim(q, d[:n]) for n in range(1, 20)), "HINT: another page vector never lowers a max."


def test_matrix_equals_single_pairs():
    qs, ds = [units(n, 6, n) for n in (3, 1, 9)], [units(n, 6, 50 + n) for n in (4, 11, 1, 7)]
    want = [[maxsim(q, d) for d in ds] for q in qs]
    np.testing.assert_allclose(score_matrix(qs, ds), want, err_msg="HINT: rows are queries, columns are pages.")


def test_page_score_does_not_depend_on_its_neighbours():
    q, short, long = np.array([[0., 1]]), np.array([[0., -1]]), units(9, 2, 3)
    assert score_matrix([q], [short])[0, 0] == -1
    assert score_matrix([q], [short, long])[0, 0] == -1, ("HINT: Lesson 4.6: a zero vector wins when all real similarities "
                                                          "are negative. Your padding took part in the max.")


def test_length_normalization_ignores_empty_query_vectors():
    q = np.concatenate([Q, np.zeros((3, 2))])
    n = length_normalized(score_matrix([Q, q], [D]), [Q, q])
    np.testing.assert_allclose(n, .9, err_msg="HINT: count the non-zero vectors only, one count per query.")


def test_strip_padding():
    x = np.array([[0., 1], [0, 0], [1, 0], [0, 0]])
    np.testing.assert_array_equal(strip_padding(x), [[0, 1], [1, 0]], err_msg="HINT: (0, 1) is a real vector.")


def test_pool_count_rule_and_unit_length():
    v = units(100, 16, 4)
    for f in (2, 3, 5, 200):
        p = pool_vectors(v, f)
        assert len(p) == max(100 // f, 1), f"HINT: factor {f} keeps max(100 // {f}, 1) clusters."
        np.testing.assert_allclose(np.linalg.norm(p, axis=1), 1, err_msg="HINT: a mean of unit vectors is shorter than 1.")
    np.testing.assert_array_equal(pool_vectors(v, 1), v)


def test_pool_merges_duplicates_first():
    v = np.repeat(units(5, 8, 5), 4, axis=0)
    p = pool_vectors(v, 4)
    assert np.isclose(np.sort(p @ v[::4].T, axis=0)[-1], 1).all(), "HINT: four copies of a vector form one cluster."


def test_pool_uses_ward_on_the_rows():
    """The input separates the pinned rule from 1 - cosine used as a distance, and from Ward on the vectors."""
    a = np.radians([5, 14, 27, 63, 97, 110, 184, 229, 292, 306])
    v = np.stack([np.cos(a), np.sin(a)], 1)
    groups = (0, 1, 2), (3, 4, 5), (6, 7, 8, 9)
    got = pool_vectors(v, 3)
    want = [v[list(g)].sum(0) for g in groups]
    want = np.array([w / np.linalg.norm(w) for w in want])
    order = lambda x: x[np.lexsort(np.round(x, 6).T)]  # noqa: E731
    assert got.shape == want.shape
    np.testing.assert_allclose(order(got), order(want), atol=1e-9, err_msg=(
        "HINT: every row of the 1 - cosine matrix is one observation; Ward compares rows by Euclidean distance."))


def test_pool_refuses_padding():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            pool_vectors(np.concatenate([units(6, 4, 0), np.zeros((2, 4))]), 2)


def test_ledger_of_lesson_4_7():
    page = page_bytes(1030, 128)
    assert page == 263_680 and round(index_gib(page, 1e6), 1) == 245.6, "HINT: fp16 is 2 bytes, GiB is 2**30."
    assert page_bytes(1030, 128, bits=1) == 16_480 and round(index_gib(page_bytes(347, 128), 2e6), 1) == 165.5
    assert round(index_gib(page_bytes(773, 4096), 1e6), 1) == 5897.5


def test_ndcg():
    s = np.array([[9., 8, 7, 6, 5, 4]] * 6)
    want = [1, 1 / np.log2(3), .5, 1 / np.log2(5), 1 / np.log2(6), 0]
    np.testing.assert_allclose(ndcg_at_5(s, np.arange(6)), want, err_msg="HINT: discount 1 / log2(rank + 2), cut at five.")
    assert ndcg_at_5(np.zeros((1, 3)), np.array([1]))[0] == pytest.approx(1 / np.log2(3)), "HINT: lower index wins a tie."
