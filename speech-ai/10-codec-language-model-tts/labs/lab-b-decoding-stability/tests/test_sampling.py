"""The two rules, checked on the README worked example and with exact distributions."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from sampling import Sampler, emitted_distribution, escape, fires, length_guards, nucleus, pick, ras_step, window

WINDOW = [512, 77, 77, 77, 300, 9, 77, 41, 41, 6]
HM = "HINT: write out m first, then each rule's inequality in terms of m."


@pytest.mark.parametrize("draw, tau, paper, code", [
    (77, 0.1, True, True), (41, 0.1, True, True), (300, 0.1, True, True), (1000, 0.1, False, False),
    (77, 0.15, True, True), (41, 0.15, True, True), (300, 0.15, True, False), (1000, 0.15, False, False)])
def test_worked_triggers(draw, tau, paper, code):
    assert fires(draw, WINDOW, 10, tau, "paper") is paper, f"draw {draw}, tau {tau}. {HM}"
    assert fires(draw, WINDOW, 10, tau, "code") is code, f"draw {draw}, tau {tau}. {HM}"
    assert fires(draw, WINDOW, 10, tau, "none") is False


def test_only_the_window_counts():
    history = [5] * 3 + [1] * 10
    assert not fires(5, history, 10, 0.1, "code") and not fires(5, history, 10, 0.1, "paper"), \
        "HINT: a match 11 codes back is outside the window."
    assert not fires(5, [], 10, 0.1, "code") and not fires(5, [], 10, 0.1, "paper"), \
        "HINT: with no history there is nothing to repeat. Check the equality case of the paper's rule."
    assert fires(5, [5], 10, 0.1, "code") and fires(5, [5], 10, 0.1, "paper"), \
        "HINT: the normaliser is the window size, also when history is shorter."


def test_window_content_differs():
    assert window([1, 2], [3], "paper") == [1, 2, 3] and window([1, 2], [3], "code") == [3], \
        "HINT: Lesson 10.3, 'Window content'."


def test_worked_escape():
    p = np.zeros(80)
    p[[77, 41, 6, 9]] = 0.6, 0.3, 0.06, 0.04
    before = p.copy()
    assert escape(p, 77, "paper")[77] == pytest.approx(0.6), "HINT: the paper's resample can draw the same code."
    out = escape(p, 77, "code")
    assert out[77] == 0 and out[41] == pytest.approx(0.75), "HINT: mask one code, renormalise the rest."
    assert np.array_equal(p, before), "HINT: the caller still needs p."
    certain = np.eye(80)[77]
    assert escape(certain, 77, "code")[77] == 1, "HINT: the contract defines the case with no mass left."


def test_nucleus_caps():
    p = np.array([0.1, 0.5, 0.05, 0.25, 0.1])
    assert nucleus(p, 0.8, 25) == pytest.approx([0.1 / 0.85, 0.5 / 0.85, 0, 0.25 / 0.85, 0]), \
        "HINT: the code that crosses top_p is kept; ties go to the lower index."
    assert nucleus(p, 0.8, 2) == pytest.approx([0, 2 / 3, 0, 1 / 3, 0]), "HINT: both caps apply."
    assert np.count_nonzero(nucleus(p, 0.0001, 25)) == 1, "HINT: never return an empty nucleus."


dists = st.lists(st.integers(0, 9), min_size=6, max_size=6).filter(any).map(lambda w: np.array(w) / sum(w))
hist = st.lists(st.integers(0, 5), max_size=14)


@settings(max_examples=60, deadline=None)
@given(dists, hist, st.sampled_from(["paper", "code", "none"]))
def test_emitted_is_a_distribution(p, history, rule):
    d = emitted_distribution(p, history, Sampler(rule))
    assert d.sum() == pytest.approx(1) and d.min() >= 0, "HINT: every draw is either kept or replaced, never both."
    if rule == "none":
        assert d == pytest.approx(nucleus(p, 0.8, 25))


def test_emitted_worked_numbers():
    p = np.array([0.6, 0.3, 0.1])
    # top_p 0.8 keeps codes 0 and 1 with 2/3 and 1/3. Only code 0 is in the history.
    code = emitted_distribution(p, [0], Sampler("code"))
    paper = emitted_distribution(p, [0], Sampler("paper"))
    assert code == pytest.approx([0, 1 / 3 + 2 / 3 * 0.75, 2 / 3 * 0.25]), \
        "HINT: the replacement comes from the full distribution, so codes outside the nucleus can appear."
    assert paper == pytest.approx([2 / 3 * 0.6, 1 / 3 + 2 / 3 * 0.3, 2 / 3 * 0.1])


def test_sampled_steps_follow_the_exact_distribution():
    p, rng = np.array([0.5, 0.2, 0.2, 0.1]), np.random.default_rng(4)
    for rule in ("paper", "code"):
        s, count = Sampler(rule), np.zeros(4)
        for _ in range(6000):
            count[ras_step(p, [0, 2], s, *rng.random(2))[0]] += 1
        assert np.abs(count / 6000 - emitted_distribution(p, [0, 2], s)).max() < 0.03, \
            "HINT: which uniform goes with which draw?"
    assert ras_step(p, [0], Sampler("code"), 0.0, 0.99) == (3, True)
    assert ras_step(p, [], Sampler("code"), 0.0, 0.99) == (0, False)
    assert pick(p, 0.0) == 0


def test_guards():
    assert length_guards(40, 0) == (80, 800) and length_guards(12, 0) == (24, 240)
    assert length_guards(150 + 30, 30) == (300, 3000), "HINT: prompt text is part of text_len but is not spoken again."
