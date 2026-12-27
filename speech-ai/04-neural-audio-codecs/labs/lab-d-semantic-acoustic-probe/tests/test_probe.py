"""Probe plumbing: names not numbers, no leaks between splits, a floor, and the right unit."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from probe import cosine, fit_probe, histograms, one_hot, paired_interval, predict, shuffled, split_groups


def test_one_hot():
    x = one_hot(np.array([[0, 2], [1, 0]]), 3)
    assert x.tolist() == [[1, 0, 0, 0, 0, 1], [0, 1, 0, 1, 0, 0]], "HINT: column q * size + k."


def test_histograms_have_one_row_per_utterance():
    codes = np.array([[0, 1], [0, 0], [1, 1], [1, 1], [0, 1]])
    ids, x = histograms(codes, np.array([7, 7, 7, 3, 3]), 2)
    assert ids.tolist() == [3, 7], "HINT: ascending group ids."
    assert x == pytest.approx(np.array([[.5, .5, 0, 1], [2 / 3, 1 / 3, 1 / 3, 2 / 3]])), \
        "HINT: a mean, so that long utterances do not weigh more."


@settings(max_examples=60, deadline=None)
@given(st.lists(st.integers(0, 9), min_size=4, max_size=60).filter(lambda g: len(set(g)) > 1),
       st.floats(0.0, 1.0), st.integers(0, 99))
def test_no_group_on_both_sides(groups, share, seed):
    groups = np.array(groups)
    test = split_groups(groups, share, np.random.default_rng(seed))
    assert test.dtype == bool and test.shape == groups.shape, "HINT: a mask over rows."
    held, kept = set(groups[test]), set(groups[~test])
    assert not held & kept, "HINT: rows of one group on both sides leak."
    n = len(set(groups))
    assert len(held) == min(max(round(share * n), 1), n - 1), "HINT: both sides need a group."


def test_split_depends_on_the_draw():
    groups = np.repeat(np.arange(10), 3)
    masks = {tuple(split_groups(groups, 0.3, np.random.default_rng(s))) for s in range(20)}
    assert len(masks) > 5, "HINT: choose the groups at random."


def test_probe_separates_and_uses_a_free_constant():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    x = one_hot(np.stack([(y + 1) % 3, rng.integers(0, 3, 600)], 1), 3)
    w = fit_probe(x, y, 3)
    assert w.shape == (7, 3) and (predict(w, x) == y).all(), "HINT: level 1 fixes the label. The probe must find it."
    heavy = fit_probe(x, np.array([0] * 400 + [1] * 200), 3, ridge=1e9)
    assert heavy[-1] == pytest.approx([2 / 3, 1 / 3, 0], abs=1e-3), \
        "HINT: with a huge ridge the scores fall back to the class shares. Do not penalise the constant."
    assert np.abs(heavy[:-1]).max() < 1e-3, "HINT: the ridge shrinks every other weight."


def test_shuffled_codes_keep_statistics_and_lose_the_label():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 4000)
    codes = np.stack([y, (y + 1) % 4], 1)
    s = shuffled(codes, rng)
    assert sorted(map(tuple, s)) == sorted(map(tuple, codes)), "HINT: move whole rows."
    w = fit_probe(one_hot(s[:2000], 4), y[:2000], 4)
    assert np.mean(predict(w, one_hot(s[2000:], 4)) == y[2000:]) < 0.32, "HINT: the floor is close to chance."


def test_interval_uses_groups_and_pairs():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(12), 200)
    effect = rng.normal(0.1, 0.2, 12)[groups]
    hard = rng.normal(0, 5, 2400)                # shared difficulty: pairing removes it
    a, b = hard + effect, hard
    mean, low, high = paired_interval(a, b, groups, np.random.default_rng(3))
    assert mean == pytest.approx(effect.mean()), "HINT: a minus b, over all rows."
    assert low < mean < high and high - low < 0.4, "HINT: subtract row by row before you resample."
    _, l2, h2 = paired_interval(a, b, np.arange(2400), np.random.default_rng(3))
    assert high - low > 3 * (h2 - l2), "HINT: rows of one group are not independent. Resample groups."


def test_interval_weighs_rows_not_groups():
    a, groups = np.array([1.0] * 90 + [0.0] * 10), np.array([0] * 90 + [1] * 10)
    mean, low, high = paired_interval(a, np.zeros(100), groups, np.random.default_rng(4))
    assert (mean, low, high) == pytest.approx((0.9, 0.0, 1.0)), "HINT: mean over all rows of the drawn groups."
    a, groups = np.array([1.0] * 1000 + [0.0] * 9), np.array([0] * 1000 + list(range(1, 10)))
    assert paired_interval(a, np.zeros(1009), groups, np.random.default_rng(6))[2] > 0.99,         "HINT: a drawn group brings all its rows. Do not average the group means."
    a = np.array([1.0] * 90 + [0.0] * 10)
    lots = paired_interval(a, np.zeros(100), np.arange(100) // 10, np.random.default_rng(5))
    assert lots[0] == pytest.approx(0.9) and lots[1:] == pytest.approx((0.7, 1.0), abs=0.01), "HINT: 2.5 and 97.5 percent."


def test_cosine():
    assert cosine(np.array([3.0, 4.0]), np.array([6.0, 8.0])) == pytest.approx(1), "HINT: length does not matter."
    assert cosine(np.array([1.0, 0.0]), np.array([-2.0, 0.0])) == pytest.approx(-1), "HINT: the sign does."
