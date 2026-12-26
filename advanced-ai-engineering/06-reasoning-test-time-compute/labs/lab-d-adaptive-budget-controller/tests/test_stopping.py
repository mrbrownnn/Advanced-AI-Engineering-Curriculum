"""Lab D: the exact early stop, checked against every possible continuation (Lesson 6.5)."""
from collections import Counter
from itertools import product

import pytest
from hypothesis import given, settings, strategies as st

from stopping import should_stop, vote_with_stop

H = "HINT: give every remaining vote to the strongest rival, or to an answer nobody gave yet. Can it catch up?"


def test_worked_example():
    assert should_stop(["x"] * 3, 5), H
    assert not should_stop(["x"] * 2, 5) and not should_stop(["x", "x", "x", "y"], 6), H
    assert not should_stop(["x", "x", "x"], 6), f"Three remaining votes can still tie. {H}"
    assert should_stop(["x", "x", "x", "y", "z", "w"], 7), f"3 of 7 is no majority, but one vote cannot close the gap. {H}"
    assert not should_stop([], 3), "HINT: with no votes there is no leader."


@settings(max_examples=150, deadline=None, derandomize=True)
@given(st.integers(1, 6).flatmap(lambda k: st.tuples(st.just(k), st.lists(st.sampled_from("ab"), min_size=1, max_size=k))))
def test_stops_exactly_when_nothing_can_change(case):
    k, votes = case
    outcomes = set()
    for rest in product("abz", repeat=k - len(votes)):
        c = Counter([*votes, *rest])
        top = max(c.values())
        outcomes.add(tuple(sorted(a for a in c if c[a] == top)))
    fixed = len(outcomes) == 1 and len(next(iter(outcomes))) == 1
    assert should_stop(votes, k) == fixed, f"votes={votes} k_max={k}. {H}"


def test_vote_with_stop_saves_votes_not_quality():
    assert vote_with_stop(["7", "7", "7", "9", "9"], 5) == ("7", 3), H
    assert vote_with_stop(["7", "9", "9", "7", "3"], 5) == ("7", 5), "HINT: a final tie goes to the answer drawn first."
    for votes in product("abc", repeat=5):
        c = Counter(votes)
        full = max(c, key=c.__getitem__)
        assert vote_with_stop(list(votes), 5)[0] == full, f"{votes}: the early answer differs from the full vote. {H}"


def test_used_never_exceeds_the_cap():
    with_cap = [vote_with_stop(list("abcabc"), k)[1] for k in range(1, 7)]
    assert with_cap == pytest.approx([1, 2, 3, 4, 5, 6]), "HINT: split votes must run to the cap, and no further."
