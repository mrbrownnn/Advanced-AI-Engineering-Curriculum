"""Lab A: the parser decides what counts as an answer (Lesson 6.1)."""
import pytest

from answer_parser import canonical_number, parse_answer, split_rationale

H = "HINT: equal values need one form, different values need different forms, and a cut rationale has no answer."


@pytest.mark.parametrize("raw", ["1240", "1,240", "$1,240", "1240.", "1240.0", " 1240 ", "$1240.00"])
def test_equal_values_merge(raw):
    assert canonical_number(raw) == "1240", f"{raw!r}. {H}"


@pytest.mark.parametrize("raw,want", [("-7", "-7"), ("7", "7"), ("3.5", "3.5"), ("35", "35"), ("100", "100"),
                                      ("-0", "0"), ("0.50", "0.5"), ("1000000", "1000000")])
def test_different_values_stay_apart(raw, want):
    assert canonical_number(raw) == want, f"{raw!r}. {H}"


@pytest.mark.parametrize("raw", ["", "unsure", "12kg", "12 or 13", "1,24", "--7"])
def test_non_numbers_are_rejected(raw):
    assert canonical_number(raw) is None, f"{raw!r} is not exactly one number. {H}"


def test_truncated_rationale_has_no_answer():
    text = "Step 1 : combining the terms I now get 1240 ."
    assert parse_answer(text) is None, f"A running value was taken as the answer. {H}"
    assert parse_answer(text + " Final answer:") is None, H
    assert parse_answer("") is None, H


def test_last_complete_marker_wins():
    text = "Step 1 : get 5 . Final answer: 5 Wait Step 2 : get 9 . Final answer: 9."
    assert parse_answer(text) == "9", f"The model revised its answer. {H}"
    assert parse_answer(text + " Wait Final answer:") == "9", f"The last marker is empty; use the last complete one. {H}"


def test_split_rationale():
    assert split_rationale("a b Final answer: 5 Wait Final answer: 6").strip() == "a b", H
    assert split_rationale("a b") == "a b", H
