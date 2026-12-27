from itertools import combinations

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mas import log_likelihood, mas, path_score


def all_durations(n, t):
    for cuts in combinations(range(1, t), n - 1):
        yield np.diff([0, *cuts, t])


def test_lesson_examples():
    a = [[-1, -1, -5, -6], [-6, -4, -1, -1]]
    score, d = mas(a)
    assert (score, list(d)) == (-4, [2, 2]), "HINT: Lesson 8.4 worked example. Entries with i > j cannot be reached."
    a[1][1] = -0.5
    score, d = mas(a)
    assert (score, list(d)) == (-3.5, [1, 3]), "HINT: walk back through the recurrence, not the row maxima."


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 4), st.integers(0, 4), st.integers(0, 10**6))
def test_optimal_and_valid(n, extra, seed):
    ll = np.random.default_rng(seed).normal(size=(n, n + extra))
    score, d = mas(ll)
    assert d.sum() == n + extra and d.min() >= 1, "HINT: durations sum to T and no symbol is empty."
    best = max(path_score(ll, c) for c in all_durations(n, n + extra))
    assert score == pytest.approx(best), "HINT: some valid alignment scores higher than your table."
    assert path_score(ll, d) == pytest.approx(score), "HINT: the durations do not earn the score you returned."


def test_ties_start_the_symbol():
    assert list(mas(np.zeros((2, 4)))[1]) == [3, 1], "HINT: walking back, a tie moves to the previous symbol."


def test_no_path_when_frames_are_too_few():
    with pytest.raises(ValueError):
        mas(np.zeros((3, 2)))
    assert list(mas(np.zeros((3, 3)))[1]) == [1, 1, 1], "HINT: T == L has exactly one path."


def test_log_likelihood():
    x, m = np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 1.0]]), np.array([[0.0, 0.0], [1.0, 1.0]])
    got = log_likelihood(x, m, [1.0, 2.0])
    assert got.shape == (2, 3), "HINT: symbols are rows, frames are columns."
    assert got[0, 1] == pytest.approx(-2 - np.log(2 * np.pi)), "HINT: include the constant for both dimensions."
    assert got[1, 2] == pytest.approx(-2 * np.log(2) - np.log(2 * np.pi)), "HINT: log sigma counts once per dimension."
