"""Lab B: PSI policy and slice harm (Lesson 8.3, Worked Example 2)."""
import numpy as np
import pytest

import signals as Sg

REF, CUR = [120, 380, 400, 100], [300, 350, 350, 0]
HZERO = "HINT: the zero-bin policy is part of the metric (Worked Example 2)."


def test_psi_two_bins():
    assert abs(Sg.psi([70, 30], [40, 60]) - 0.376) < 5e-4, "HINT: (p - q) ln(p / q), summed, on shares."
    assert Sg.psi([40, 60], [400, 600]) == pytest.approx(0, abs=1e-12), "HINT: compare shares, not counts."


def test_psi_zero_policies():
    with pytest.raises(ValueError):
        Sg.psi(CUR, REF)
    with pytest.raises(ValueError):
        Sg.psi([1, 2], [1, 2, 3])
    assert abs(Sg.psi(CUR, REF, 0.5) - 0.702) < 6e-4, HZERO
    assert abs(Sg.psi(CUR, REF, 5) - 0.465) < 6e-4, HZERO
    g = [[0], [1], [2, 3]]
    assert list(Sg.merge_bins(CUR, g)) == [300, 350, 350], "HINT: merged counts are sums."
    assert abs(Sg.psi(Sg.merge_bins(CUR, g), Sg.merge_bins(REF, g)) - 0.221) < 6e-4, HZERO


def test_eps_is_added_before_normalizing():
    got = Sg.psi([9, 1], [50, 50], 1.0)
    p, q = np.array([10 / 12, 2 / 12]), np.array([0.5, 0.5])
    assert got == pytest.approx(float(((p - q) * np.log(p / q)).sum())), "HINT: denominator is n + B * eps, per histogram."


@pytest.mark.parametrize("groups", [[[0], [1], [2]], [[0], [1], [2, 3], [3]], [[0, 1, 2, 3, 4]]])
def test_merge_refuses_lost_or_reused_bins(groups):
    with pytest.raises(ValueError):
        Sg.merge_bins(REF, groups)


def test_bins_are_exhaustive():
    ref = np.arange(1000.0)
    edges = Sg.quantile_edges(ref, 4)
    assert len(edges) == 3 and list(Sg.bin_counts(ref, edges)) == [250] * 4, "HINT: interior quantiles only."
    c = Sg.bin_counts([-1e9, 1e9, 5e8], edges)
    assert list(c) == [1, 0, 0, 2], "HINT: outer bins are open; extreme values must be counted."
    assert list(Sg.bin_counts([1.0, 2.0], np.array([1.0, 2.0]))) == [0, 1, 1], "HINT: a value on an edge goes right."


def batch(n_common, wrong_common, n_rare, wrong_rare):
    y = np.zeros(n_common + n_rare, int)
    yhat = y.copy()
    yhat[:wrong_common] = 1
    yhat[n_common:n_common + wrong_rare] = 1
    return {"x": y * 1.0, "y": y, "yhat": yhat, "slice": np.array(["common"] * n_common + ["rare"] * n_rare)}


def test_slice_errors():
    got = Sg.slice_errors(batch(90, 9, 10, 5))
    assert got == {"all": (100, 0.14), "common": (90, 0.1), "rare": (10, 0.5)}, "HINT: rate within each slice, plus counts."


def test_harm_needs_the_slice_view():
    ref = batch(980, 98, 20, 2)
    assert Sg.is_harmful(ref, batch(980, 98, 20, 14)), "HINT: overall error rose only 1.2 points; look at the rare slice."
    assert Sg.is_harmful(ref, batch(980, 140, 20, 2)), "HINT: overall error rose by more than 2 points."
    assert not Sg.is_harmful(ref, batch(980, 10, 20, 0)), "HINT: a large change that lowers error is not harm."
    assert not Sg.is_harmful(ref, batch(980, 100, 20, 3)), "HINT: respect both tolerances."
    assert not Sg.is_harmful(batch(980, 98, 20, 2), batch(980, 98, 0, 0)), "HINT: compare slices that both batches have."
