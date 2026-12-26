import math

import pytest

from budget import adoption_net, bor, c_tools, n_max, p_rand


def test_load_everything_fixture():
    assert c_tools([948] * 240) == 227_806, "HINT: overhead is paid once per call, not once per tool."
    assert c_tools([]) == 286, "HINT: check the empty case."


@pytest.mark.parametrize("mean,expected", [(948.3, 20), (26000 / 35, 26), (21000 / 11, 10), (600, 32)])
def test_budget_rows(mean, expected):
    assert n_max(0.10, 200_000, mean) == expected, "HINT: subtract the overhead first; a partial tool does not fit."


def test_budget_never_negative():
    assert n_max(0.001, 200_000, 900) == 0, "HINT: a budget smaller than the overhead loads nothing."


def test_chance_and_bits():
    assert p_rand(7, 370) == pytest.approx(7 / 370), "HINT: one relevant tool reduces to K/N."
    assert p_rand(2, 4, relevant=2) == pytest.approx(5 / 6), "HINT: with several relevant tools, count the misses."
    assert bor(0.903, 7, 370) == pytest.approx(5.58, abs=0.005), "HINT: log base 2 of observed over chance."
    assert bor(0.908, 50, 370) == pytest.approx(2.75, abs=0.005), "HINT: see Step 4 of Lesson 38.3."
    assert bor(1.0, 5, 240) == pytest.approx(math.log2(48)), "HINT: perfect recall gives the maximum."


def test_adoption_worked_example():
    common = dict(value=2.0, c_step=0.004, c_tok=3e-6, n_turns=10)
    full = adoption_net(0.06, delta_steps=4.0, delta_c_tools=4500, **common)
    compact = adoption_net(0.04, delta_steps=1.2, delta_c_tools=1500, **common)
    assert full == pytest.approx(-0.031), "HINT: definitions are re-sent on every model call."
    assert compact == pytest.approx(0.0302), "HINT: the step cost is per episode, not per turn."
    five = adoption_net(0.06, 2.0, 4.0, 0.004, 4500, 3e-6, 5)
    assert five == pytest.approx(0.0365), "HINT: which term depends on n_turns?"
