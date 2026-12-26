"""Lab A: metric semantics (Lesson 9.2) and exact search."""
import numpy as np
import pytest

from dense import exact_search, normalize, similarity

Q = np.array([1.0, 0.0])
D = np.array([[2.0, 2.0], [0.9, 0.1]])
H = "HINT: inner product rewards large |d|, L2 penalizes it, cosine ignores it."


def test_lesson92_disagreement():
    assert similarity(Q, D, "ip") == pytest.approx([2.0, 0.9]), H
    assert similarity(Q, D, "cosine") == pytest.approx([0.7071, 0.9939], abs=1e-4), H
    assert similarity(Q, D, "l2") == pytest.approx([-2.2361, -0.1414], abs=1e-4), \
        f"l2 must be a negative distance so that larger is better. {H}"
    first = {m: exact_search(Q, D, ["a", "b"], 1, m)[0][0] for m in ("ip", "cosine", "l2")}
    assert first == {"ip": "a", "cosine": "b", "l2": "b"}, H


def test_unit_vectors_make_all_metrics_agree():
    rng = np.random.default_rng(0)
    U, q = normalize(rng.normal(size=(200, 8))), normalize(rng.normal(size=8))
    ids = [f"{i:03d}" for i in range(200)]
    tops = [[i for i, _ in exact_search(q, U, ids, 20, m)] for m in ("ip", "cosine", "l2")]
    assert tops[0] == tops[1] == tops[2], f"on unit vectors |q-d|^2 = 2 - 2 q.d. {H}"


def test_normalize_zero_vector():
    out = normalize(np.array([[0.0, 0.0], [3.0, 4.0]]))
    assert np.array_equal(out[0], [0, 0]) and out[1] == pytest.approx([0.6, 0.8]), \
        "HINT: a zero vector has no direction; keep it zero, never NaN."


def test_inputs_are_not_changed():
    before = D.copy()
    similarity(Q, D, "cosine")
    assert np.array_equal(D, before), "HINT: scoring must not normalize the stored vectors in place."


def test_exact_search_matches_brute_force_threshold_and_ties():
    rng = np.random.default_rng(3)
    X = rng.integers(-2, 3, size=(80, 3)).astype(float)   # many exact ties
    ids = [f"{i:02d}" for i in rng.permutation(80)]
    q = np.array([1.0, 1.0, 0.0])
    got = exact_search(q, X, ids, 25, "ip")
    s = dict(zip(ids, X @ q))
    assert len(got) == 25 and all(v == s[i] for i, v in got), "HINT: scores must belong to their ids."
    worst = got[-1][1]
    assert all(i in dict(got) for i, v in s.items() if v > worst), "HINT: exact search may not miss a better item."
    keys = [(-v, i) for i, v in got]
    assert keys == sorted(keys), "HINT: higher score first, ties by ascending id."
    assert all(i > got[-1][0] for i, v in s.items() if v == worst and i not in dict(got)), \
        "HINT: the tie rule also decides who is cut at k."


def test_unknown_query_returns_nothing():
    assert exact_search(np.zeros(2), D, ["a", "b"], 2) == [], "HINT: a zero query has no neighbours to report."
    with pytest.raises(ValueError):
        similarity(Q, D, "dot-ish")
