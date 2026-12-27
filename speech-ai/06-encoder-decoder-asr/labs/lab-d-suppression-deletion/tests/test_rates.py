"""HR, DR, intervals, and paired trades."""
import pytest

from rates import Rate, Trade, break_even_cost, deletion_rate, emission_rate, paired_trade, wilson


def test_emission_rate_counts_clips():
    assert emission_rate(["", "thank you thank you", "  ", "bye"]) == Rate(2, 4), "HINT: one clip counts at most once."
    assert emission_rate(["x"] * 62 + [""] * 38).value == 0.62


def test_deletion_rate_needs_reference_words():
    refs = ["yes", "thank you", "no no no", "okay"]
    assert deletion_rate(refs, ["yes", "you", "", "bye"]) == Rate(2, 4), \
        "HINT: 'bye' for 'okay' is an invention, not a recovery. One word of two is enough to be recovered."
    with pytest.raises(ValueError):
        deletion_rate(refs, ["yes"])


def test_wilson_interval():
    low, high = wilson(Rate(3, 200))
    assert (low, high) == (pytest.approx(0.00511, abs=1e-4), pytest.approx(0.04314, abs=1e-4)), \
        "HINT: the formula is in the starter hint; check the half width."
    low, high = wilson(Rate(0, 210))
    assert low == 0 and 0.015 < high < 0.02, "HINT: zero losses in 210 trials still allow a real rate above zero."
    low, high = wilson(Rate(5, 5))
    assert high == 1 and low < 0.6


def test_paired_trade():
    base_n, new_n = ["a", "a", "", ""], ["", "b", "c", ""]
    refs, base_s, new_s = ["yes", "no", "okay", "bye"], ["yes", "no", "", "bye"], ["yes", "", "okay", "yes"]
    assert paired_trade(base_n, new_n, refs, base_s, new_s) == Trade(1, 1, 2, 1), \
        "HINT: compare each clip with itself before and after. Is 'yes' a recovery of 'bye'?"


def test_break_even_cost():
    a, b = Trade(53, 0, 18, 0), Trade(42, 0, 1, 0)
    assert break_even_cost(a, b) == pytest.approx(11 / 17) == break_even_cost(b, a), \
        "HINT: Lesson 6.7 guided practice: 53 fixed and 18 lost against 42 fixed and 1 lost."
    assert break_even_cost(Trade(50, 0, 1, 0), Trade(40, 0, 2, 0)) is None, "HINT: the first is better on both counts."
    assert break_even_cost(a, a) is None and break_even_cost(a, Trade(40, 0, 18, 0)) is None
    assert break_even_cost(Trade(60, 7, 20, 2), b) == pytest.approx(11 / 17), "HINT: use net fixes and net losses."
