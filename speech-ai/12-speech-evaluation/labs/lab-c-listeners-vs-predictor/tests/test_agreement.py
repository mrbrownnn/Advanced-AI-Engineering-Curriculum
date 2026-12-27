"""The affine map, SRCC, and gaps against Lesson 12.5."""
import math

import numpy as np
import pytest
from scipy import stats

from agreement import largest_gaps, predicted_mos, ranks, srcc, system_means


def test_affine_map():
    assert [predicted_mos([o]) for o in (-1, 0, 0.5, 1)] == [1, 3, 4, 5], "HINT: 2 * mean + 3."
    assert predicted_mos([0.0, 1.0]) == 4.0, "HINT: average over the frames."
    assert predicted_mos([1.5]) == 6.0, "HINT: the code in the Space does not clip."


def test_srcc_worked_examples():
    assert srcc([3.6, 3.9, 4.1], [3.8, 4.0, 3.9]) == pytest.approx(0.5), "HINT: rank both sides first."
    assert srcc([3.1, 3.4, 3.9, 4.2], [3.3, 3.2, 4.0, 4.1]) == pytest.approx(0.8)


def test_srcc_sees_only_order():
    a = np.array([1.0, 2.0, 3.0, 4.5])
    assert srcc(a, np.exp(3 * a)) == pytest.approx(1.0), "HINT: SRCC is about ranking, not calibration."
    assert srcc(a, -a) == pytest.approx(-1.0)


def test_ties():
    assert ranks([5, 1, 5, 2]).tolist() == [3.5, 1, 3.5, 2], "HINT: tied values share the average rank."
    rng = np.random.default_rng(0)
    for _ in range(30):
        a, b = rng.integers(0, 4, 8), rng.integers(0, 4, 8)
        assert srcc(a, b) == pytest.approx(stats.spearmanr(a, b).statistic), \
            "HINT: with ties, use the Pearson correlation of the ranks."


def test_constant_side_is_undefined():
    assert math.isnan(srcc([1, 2, 3], [4, 4, 4])), "HINT: a predictor that says the same for all has no ranking."


def test_system_means_with_unequal_sizes():
    assert system_means([[1, 3], [4], [[2, 2], [5, 3]]]).tolist() == [2, 4, 3]


def test_largest_gaps():
    got = largest_gaps([[3, 4], [1, 5]], [[3.5, 4], [4, 4]], 2)
    assert got == [(1, 0, -3.0), (1, 1, 1.0)], "HINT: sort by absolute size and keep the sign."
