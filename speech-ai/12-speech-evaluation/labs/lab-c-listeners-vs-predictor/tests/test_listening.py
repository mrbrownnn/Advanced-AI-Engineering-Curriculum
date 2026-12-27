"""Intervals and screening against Lesson 12.4."""
import numpy as np
import pytest

from listening import all_separated, panel_bootstrap, screen_mushra, t_interval
from panel import acr_panel


def spread(n, s):
    """n values with mean 0 and sample standard deviation s."""
    x = np.random.default_rng(n).standard_normal(n)
    return (x - x.mean()) / x.std(ddof=1) * s


def test_worked_example_1():
    mean, lo, hi = t_interval([4, 5, 3, 4, 4])
    assert mean == 4.0 and hi - mean == pytest.approx(0.878, abs=1e-3) and mean - lo == pytest.approx(hi - mean), \
        "HINT: t with n - 1 = 4 degrees of freedom is 2.7764, and s divides by n - 1."


@pytest.mark.parametrize("n, s, half", [(10, 1.4, 1.0015), (100, 1.4, 0.2778), (20, 12, 5.616)])
def test_worked_example_2_half_widths(n, s, half):
    _, lo, hi = t_interval(spread(n, s))
    assert (hi - lo) / 2 == pytest.approx(half, abs=1e-3), "HINT: 1.96 is not the quantile for a small n."


def test_t_interval_flattens_uses_the_level_and_refuses_one_rating():
    x = np.arange(12.0).reshape(3, 4)
    assert t_interval(x) == t_interval(x.ravel()), "HINT: this function treats every rating as independent."
    assert t_interval(x, 0.8)[2] < t_interval(x, 0.95)[2], "HINT: a lower level gives a narrower interval."
    with pytest.raises(ValueError):
        t_interval([4])
        pytest.fail("HINT: the spread of one rating is unknown, not zero.")


def test_bootstrap_sees_the_listener_spread():
    x = np.repeat([[2.0], [3.0], [4.0], [5.0]], 50, axis=1)            # listeners differ, items do not
    mean, lo, hi = panel_bootstrap(x, 2000, 0)
    assert mean == 3.5 and 1.6 < hi - lo < 2.4, \
        f"width {hi - lo:.2f}. HINT: 4 listeners, not 200 ratings. The standard error is about 0.56."


def test_bootstrap_sees_the_item_spread():
    x = np.repeat([[2.0, 3.0, 4.0, 5.0]], 50, axis=0)                  # items differ, listeners do not
    _, lo, hi = panel_bootstrap(x, 2000, 0)
    assert 1.6 < hi - lo < 2.4, f"width {hi - lo:.2f}. HINT: another set of items would give another mean."


def test_bootstrap_draws_whole_rows_and_columns():
    x = acr_panel([3.4], 8, 25, seed=1)[0]
    _, lo, hi = panel_bootstrap(x, 1000, 0)
    _, tlo, thi = t_interval(x)
    assert hi - lo > 1.5 * (thi - tlo), "HINT: keep a listener's ratings together. Single cells are not the unit."
    assert panel_bootstrap(x, 50, 4) == panel_bootstrap(x, 50, 4), "HINT: the result is a function of the seed."


def test_screening_threshold_from_worked_example_3():
    ref, mid = np.full((20, 12), 97.0), np.full((20, 12), 60.0)
    ref[4, :2] = 80                 # 2 of 12 = 16.7%
    ref[9, 0] = 80                  # 1 of 12 = 8.3%
    mid[11, :2] = 95
    assert screen_mushra(ref, mid) == [4, 11], "HINT: more than 15% of the items, for either rule."


def test_mid_anchor_item_that_fools_many_counts_against_nobody():
    ref, mid = np.full((20, 12), 97.0), np.full((20, 12), 60.0)
    mid[:6, 7] = 95                 # 6 of 20 = 30% on item 7
    mid[0, 1] = 95                  # assessor 0 has one more
    assert screen_mushra(ref, mid) == [], "HINT: item 7 cannot be used. What is left for assessor 0?"
    mid[5, 7] = 60                  # now 5 of 20 = 25%, which is not more than 25%
    assert screen_mushra(ref, mid) == [0], "HINT: exactly 25% does not protect the item."


def test_percentages_are_over_all_items():
    ref, mid = np.full((20, 12), 97.0), np.full((20, 12), 60.0)
    mid[:6, :6] = 95                # six items cannot be used
    mid[10, 9] = 95                 # one bad item of 12, or of the 6 usable ones
    assert screen_mushra(ref, mid) == [], "HINT: read the docstring: which number of items is the denominator?"


def test_the_waiver_does_not_cover_the_hidden_reference():
    ref, mid = np.full((20, 12), 97.0), np.full((20, 12), 60.0)
    mid[:6, 7] = 95
    ref[3, 7:9] = 50
    assert screen_mushra(ref, mid) == [3], "HINT: only the mid-anchor scores of that item are unusable."


def test_scores_of_exactly_90():
    ref, mid = np.full((10, 4), 90.0), np.full((10, 4), 90.0)
    assert screen_mushra(ref, mid) == [], "HINT: the rules say below 90 and above 90."


def test_separation():
    assert all_separated([(3, 2.9, 3.1), (1, 0.9, 1.1), (2, 1.9, 2.1)]), "HINT: the systems are not sorted."
    assert not all_separated([(1, 0.5, 1.5), (2, 1.5, 2.5)]), "HINT: touching ends count as overlap."
    assert not all_separated([(3, 0, 6), (1, 0.9, 1.1), (9, 8, 10)])
