"""Lab B: normalization and tie rules decide what a vote means (Lesson 6.2)."""
import pytest

from voting import normalize, plurality, strict_majority

HM = "HINT: a normalizer can fail in two ways: splitting one answer into several, or merging two answers into one."
HV = "HINT: plurality needs the most votes, a strict majority needs more than half. What does your tie rule say?"


@pytest.mark.parametrize("group", [["1024", "1,024", " 1024 ", "1024.0", "$1,024", "2048/2", "+1024"],
                                   ["0.5", "1/2", "2/4", "50%", "0.50"], ["-7", "-7.0", "-14/2"]])
def test_equal_values_merge(group):
    got = {normalize(t) for t in group}
    assert len(got) == 1 and None not in got, f"{group} -> {got}. {HM}"


def test_canonical_form():
    assert normalize("1,024") == "1024" and normalize("50%") == "1/2" and normalize("-3.5") == "-7/2", HM


@pytest.mark.parametrize("a,b", [("-7", "7"), ("3.5", "35"), ("5", "5%"), ("1/2", "12"), ("1,024", "1.024")])
def test_different_values_stay_apart(a, b):
    assert None not in (normalize(a), normalize(b)), f"{a!r} and {b!r} are both valid. {HM}"
    assert normalize(a) != normalize(b), f"{a!r} and {b!r} were merged. {HM}"


@pytest.mark.parametrize("text", ["", "cannot determine", "3/0", "12 13", "7 or 9", "1,2"])
def test_unparseable(text):
    assert normalize(text) is None, f"{text!r}. {HM}"


def test_plurality_is_not_majority():
    votes = ["42", "40", "41", "42", "39"]
    assert plurality(votes) == "42", HV
    assert strict_majority(votes) is None, HV
    assert plurality(["7", "9", "9", "7", "9"]) == "9" == strict_majority(["7", "9", "9", "7", "9"]), HV
    assert strict_majority(["7", "7", "9", "9"]) is None, f"Exactly half is not more than half. {HV}"


def test_tie_rules():
    votes = ["5", "3", "3", "5", "1"]
    assert plurality(votes, "wrong") is None, HV
    assert plurality(votes, "first") == "5", f"First means first drawn, not smallest. {HV}"
    with pytest.raises(ValueError):
        plurality(votes, "random")


def test_invalid_parses_do_not_vote():
    H = "HINT: failed parses are not a shared answer, but they still occupy a seat in 'more than half'."
    votes = [None, None, None, "4", "4"]
    assert plurality(votes) == "4", H
    assert strict_majority(votes) is None, H
    assert plurality([None, None]) is None and plurality([]) is None, H
