"""The rules against the worked examples of Lesson 12.3."""
import math

import pytest

from aggregate import filtered_mean, group_mean, pooled, top_group_share, utterance_mean


def test_example_1_two_utterances():
    assert pooled([2, 0], [2, 18]) == pytest.approx(0.10), "HINT: every reference word has the same weight."
    assert utterance_mean([2, 0], [2, 18]) == pytest.approx(0.50), "HINT: every utterance has the same weight."


def test_example_2_filter():
    e, n = [0, 1, 0, 4], [10, 10, 10, 2]
    assert utterance_mean(e, n) == pytest.approx(0.525)
    assert filtered_mean(e, n) == (pytest.approx(0.1 / 3), 1), "HINT: divide by the utterances that are left."
    assert pooled(e, n) == pytest.approx(0.15625)


def test_filter_keeps_the_limit_and_survives_an_empty_result():
    assert filtered_mean([5, 6], [10, 10]) == (pytest.approx(0.5), 1), "HINT: the rule drops WER > 0.5, not >= 0.5."
    mean, dropped = filtered_mean([9], [10])
    assert math.isnan(mean) and dropped == 1, "HINT: no utterance left is not a WER of 0."


def test_rules_agree_when_rates_are_equal():
    e, n = [1, 1, 6], [5, 5, 30]
    assert pooled(e, n) == pytest.approx(utterance_mean(e, n)) == pytest.approx(0.2)


def test_group_mean():
    e, n, g = [1, 3, 0, 1, 6], [10, 10, 90, 10, 10], ["a", "a", "b", "b", "c"]
    assert group_mean(e, n, g) == pytest.approx((4 / 20 + 1 / 100 + 6 / 10) / 3), \
        "HINT: pool inside a group, then average the groups without weights."


def test_top_group():
    who, share = top_group_share([1, 5, 1, 3], ["x", "y", "x", "y"])
    assert who == "y" and share == pytest.approx(0.8), "HINT: sum errors per group before you compare."
