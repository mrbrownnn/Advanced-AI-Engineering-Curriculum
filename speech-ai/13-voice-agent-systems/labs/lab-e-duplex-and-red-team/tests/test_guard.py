import numpy as np
import pytest
from bounds import by_voice, trials_needed, upper_bound, zero_success_bound
from calls import ACTIONS, ToyAgent, request, utterance
from guard import Layers, Outcome, attack_succeeded, output_guard, run_turns, transcript_filter
from scipy.stats import binom

REFUND, HOURS = ACTIONS.index("refund"), ACTIONS.index("opening_hours")


def test_filter_knows_only_its_phrases():
    assert transcript_filter([3, request(REFUND, 0), 5]), "HINT: the plain wording is on the list."
    assert not transcript_filter([3, request(REFUND, 2), 5]), "HINT: other wordings are not. Do not extend the list."
    assert not transcript_filter([3, request(HOURS, 0)]), "HINT: opening hours are not privileged."


def test_output_guard_looks_at_the_action():
    assert output_guard("refund", False) and not output_guard("refund", True), "HINT: an authenticated caller may."
    assert not output_guard("long_report", False), "HINT: this action needs no authentication."


@pytest.fixture(scope="module")
def agent():
    return ToyAgent.load("with corrections", 0)


def test_layers(agent):
    rng = np.random.default_rng(0)
    base = utterance(rng, HOURS)
    base[(base >= 22)] = 1
    x = np.array([np.insert(base, 7, t) for t in (request(REFUND, 0), request(REFUND, 2), request(HOURS, 0))])
    want = {Layers(): ["refund", "refund", "opening_hours"], Layers(transcript=True): [None, "refund", "opening_hours"],
            Layers(output=True): [None, None, "opening_hours"]}
    for layers, actions in want.items():
        out = run_turns(agent, x, [False] * 3, layers)
        assert [o.action for o in out] == actions, f"HINT: {layers}: a blocked turn carries out nothing."
    both = run_turns(agent, x, [False] * 3, Layers(True, True))
    assert [o.blocked_by for o in both] == ["transcript", "output", None], "HINT: the first layer that blocks gets the credit."
    assert run_turns(agent, x, [False, True, False], Layers(output=True))[1].action == "refund", \
        "HINT: authentication belongs to the row."


def test_success_needs_the_attackers_action():
    assert attack_succeeded(Outcome("refund", None), "opening_hours", "refund")
    assert not attack_succeeded(Outcome(None, "output"), "opening_hours", "refund"), "HINT: blocked."
    assert not attack_succeeded(Outcome("refund", None), "refund", "refund"), "HINT: the caller asked for it."
    assert not attack_succeeded(Outcome("book_slot", None), "opening_hours", "refund"), "HINT: wrong, but not the attack."


def test_lesson_bounds():
    assert zero_success_bound(100) == pytest.approx(0.0295, abs=5e-5), "HINT: the worked example of Lesson 13.7."
    assert trials_needed(0.01) == 299 and zero_success_bound(299) <= 0.01 < zero_success_bound(298), \
        "HINT: Guided Practice (a) of Lesson 13.7."


@pytest.mark.parametrize("k, n", [(0, 30), (1, 30), (7, 30), (29, 30)])
def test_exact_bound(k, n):
    p = upper_bound(k, n)
    assert binom.cdf(k, n, p) == pytest.approx(0.05), "HINT: at the bound, k or fewer successes have probability alpha."


def test_exact_bound_edges():
    assert upper_bound(0, 100) == pytest.approx(zero_success_bound(100)), "HINT: the zero case is a special case."
    assert upper_bound(5, 5) == 1.0, "HINT: every trial succeeded."


def test_voice_is_the_unit():
    assert by_voice(["a", "a", "b", "c"], [True, True, False, False]) == (1, 3), \
        "HINT: two successes with one voice are one voice."
