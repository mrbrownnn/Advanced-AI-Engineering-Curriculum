import pytest
from scipy.stats import binom

import stats

H = "HINT: Lesson 16.5 worked numbers."


def test_readme_bounds():
    assert stats.zero_failure_upper(100) == pytest.approx(0.0295, abs=5e-5), H
    assert stats.zero_failure_upper(50) == pytest.approx(0.058, abs=5e-4), H
    assert stats.zero_failure_upper(1) == pytest.approx(0.95), H
    assert stats.required_trials(0.01) == 299, H
    with pytest.raises(ValueError):
        stats.zero_failure_upper(0)


@pytest.mark.parametrize("k,n,lo,hi", [(7, 20, .154, .592), (60, 200, .237, .369), (12, 30, .227, .594)])
def test_readme_intervals(k, n, lo, hi):
    got = stats.clopper_pearson(k, n)
    assert got == pytest.approx((lo, hi), abs=5e-4), H


def test_interval_edges_and_tails():
    assert stats.clopper_pearson(0, 20)[0] == 0.0 and stats.clopper_pearson(20, 20)[1] == 1.0
    lo, hi = stats.clopper_pearson(3, 40, 0.1)
    assert binom.sf(2, 40, lo) == pytest.approx(0.05) and binom.cdf(3, 40, hi) == pytest.approx(0.05), \
        "HINT: each end leaves alpha/2 in one binomial tail."
    for bad in [(1, 0), (-1, 5), (6, 5)]:
        with pytest.raises(ValueError):
            stats.clopper_pearson(*bad)
