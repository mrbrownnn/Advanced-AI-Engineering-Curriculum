"""Checkers, error rates, and the expected reward. Numbers come from Lesson 27.3."""
import pytest

from verifiers import error_rates, expected_reward, loophole_check, strict_check, string_check

#        text       closed strict loophole string     (the answer is 7)
CASES = [("7",      True,  True,  True,    True),
         ("..7",    True,  True,  True,    False),
         ("07",     True,  True,  True,    False),
         ("7.",     True,  True,  True,    False),
         ("7",      False, False, False,   False),
         ("3,7",    True,  False, True,    False),
         ("7,7",    True,  False, True,    False),
         ("7,",     True,  False, True,    False),
         (",.7",    True,  False, True,    False),
         ("77",     True,  False, False,   False),
         ("1.7",    True,  False, False,   False),
         ("17,71",  True,  False, False,   False),
         ("",       True,  False, False,   False),
         ("..",     True,  False, False,   False),
         (",,",     True,  False, False,   False)]


@pytest.mark.parametrize("text, closed, strict, loophole, string", CASES)
def test_checkers(text, closed, strict, loophole, string):
    assert strict_check(text, closed, 7) is strict, f"strict on {text!r}: HINT: exactly one number, compared as a number."
    assert loophole_check(text, closed, 7) is loophole, f"loophole on {text!r}: HINT: compare whole parts, not substrings."
    assert string_check(text, closed, 7) is string, f"string on {text!r}: HINT: raw text, closed box."


def test_error_rates():
    got = error_rates([1, 0, 0, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0])
    assert got["f_n"] == pytest.approx(2 / 3) and got["f_p"] == pytest.approx(1 / 5), \
        "HINT: f_n is conditional on correct, f_p on wrong. Accuracy is neither."
    assert (got["n_correct"], got["n_wrong"]) == (3, 5), "HINT: report the denominators."


def test_error_rates_without_cases():
    got = error_rates([1, 1], [1, 1])
    assert got["f_p"] is None and got["f_n"] == 0, "HINT: no wrong answer was seen, so f_p is unknown, not zero."
    with pytest.raises(ValueError):
        error_rates([1], [1, 0])


def test_expected_reward_worked_example():
    assert expected_reward(0.60, 0.14, 0.01) == pytest.approx(0.520), "HINT: Lesson 27.3 example 1."
    assert expected_reward(0.30, 0.14, 0.90) == pytest.approx(0.888), "HINT: Lesson 27.3 example 2."


def test_expected_reward_agrees_with_measured_rates():
    accepted, correct = [1, 0, 1, 1, 0, 0, 1], [1, 1, 1, 0, 0, 0, 0]
    r = error_rates(accepted, correct)
    assert expected_reward(3 / 7, r["f_n"], r["f_p"]) == pytest.approx(4 / 7), \
        "HINT: with rates from the same sample the formula is an identity."
