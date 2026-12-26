"""Lab B: shift families and their invariants (Lesson 8.3, Worked Example 1)."""
import numpy as np
import pytest

import shifts as Sh

S = np.array([[0.36, 0.04], [0.18, 0.42]])      # rows a, b; columns y = 0, 1
RULE = [0, 1]
HINV = "HINT: name the factor that changed and the factor you assumed fixed."


def test_factors():
    f = Sh.factors(S)
    assert np.allclose(f["P(X)"], [0.4, 0.6]) and np.allclose(f["P(Y)"], [0.54, 0.46]), "HINT: row and column sums."
    assert np.allclose(f["P(Y|X)"][:, 1], [0.10, 0.70]), "HINT: P(Y=1|a) = P(a,1) / P(a)."
    assert np.allclose(f["P(X|Y)"][0], [0.36 / 0.54, 0.04 / 0.46]), "HINT: P(a|Y=y) = P(a,y) / P(y)."


def test_lesson_table():
    t1 = Sh.covariate_shift(S, [0.7, 0.3])
    t2 = Sh.concept_shift(t1, [[0.6, 0.4], [0.3, 0.7]])
    t3 = Sh.label_shift(S, [0.8, 0.2])
    assert np.allclose(t1, [[0.63, 0.07], [0.09, 0.21]]), f"T1. {HINV}"
    assert np.allclose(t2, [[0.42, 0.28], [0.09, 0.21]]), f"T2. {HINV}"
    assert np.allclose(t3, [[0.533, 0.017], [0.267, 0.183]], atol=6e-4), f"T3. {HINV}"
    got = [Sh.rule_error(t, RULE) for t in (S, t1, t2, t3)]
    assert np.allclose(got, [0.22, 0.16, 0.37, 0.284], atol=6e-4), "HINT: error is P(a,1) + P(b,0)."
    assert [Sh.name_shift(S, t) for t in (S, t1, t2, t3)] == ["none", "covariate", "mixed", "label"], HINV


def test_guided_practice_concept():
    t4 = Sh.concept_shift(S, [[0.6, 0.4], [0.3, 0.7]])
    assert np.allclose(t4, [[0.24, 0.16], [0.18, 0.42]]) and abs(Sh.rule_error(t4, RULE) - 0.34) < 1e-9, HINV
    assert Sh.name_shift(S, t4) == "concept" and Sh.held_invariant(S, t4) == {"P(X)"}, HINV


def test_label_shift_moves_p_y_given_x():
    assert Sh.held_invariant(S, Sh.label_shift(S, [0.8, 0.2])) == {"P(X|Y)"}, \
        "HINT: under label shift P(Y|X) changes as a consequence."


@pytest.mark.parametrize("seed", range(10))
def test_families_on_random_joints(seed):
    rng = np.random.default_rng(seed)
    j = rng.dirichlet(np.ones(12)).reshape(4, 3) + 0.01
    j /= j.sum()
    px, py = rng.dirichlet(np.ones(4) * 5), rng.dirichlet(np.ones(3) * 5)
    cond = rng.dirichlet(np.ones(3) * 5, size=4)
    for out, name, held in [(Sh.covariate_shift(j, px), "covariate", "P(Y|X)"), (Sh.label_shift(j, py), "label", "P(X|Y)"),
                            (Sh.concept_shift(j, cond), "concept", "P(X)")]:
        assert out.shape == j.shape and abs(out.sum() - 1) < 1e-9, "HINT: the result is still a joint distribution."
        assert Sh.name_shift(j, out) == name and held in Sh.held_invariant(j, out), HINV
