"""The exact rule, checked with exact fractions and no sampling."""
from fractions import Fraction as F

import pytest
from hypothesis import given, settings, strategies as st

from speculative import accept_prob, emitted_distribution, enumerate_joint, residual, verify

HRES = "HINT: does sum(max(0, p - q)) equal 1 - beta in your table?"
HJOINT = "HINT: write out one path that rejects draft 1. On which token is position 2 conditioned?"
P = [F(5, 10), F(3, 10), F(2, 10)]
Q = [F(2, 10), F(2, 10), F(6, 10)]
P2 = [[F(6, 10), F(3, 10), F(1, 10)], [F(1, 10), F(1, 10), F(8, 10)], [F(1, 3), F(1, 3), F(1, 3)]]
Q2 = [[F(3, 10), F(3, 10), F(4, 10)], [F(5, 10), F(4, 10), F(1, 10)], [F(1, 3), F(1, 3), F(1, 3)]]

dists = st.lists(st.integers(0, 6), min_size=3, max_size=3).filter(any).map(lambda w: [F(x, sum(w)) for x in w])


def test_worked_example_a():
    assert [accept_prob(P, Q, t) for t in range(3)] == [1, 1, F(1, 3)], "HINT: cap the ratio at 1."
    assert residual(P, Q) == [F(3, 4), F(1, 4), 0], HRES
    assert emitted_distribution(P, Q) == P, HRES
    assert residual(P, P) == P, "HINT: the contract defines the case that never rejects."


def test_guided_practice():
    p, q = P2[0], Q2[0]
    assert [accept_prob(p, q, t) for t in range(3)] == [1, 1, F(1, 4)] and residual(p, q) == [1, 0, 0], HRES


def test_counterexamples_give_the_published_wrong_answers():
    assert emitted_distribution(P, Q, resample="target") == [F(40, 100), F(32, 100), F(28, 100)], \
        "HINT: Lesson 5.5, counterexample 1."
    assert emitted_distribution(P, Q, draft="argmax") == [F(1, 2), F(1, 6), F(1, 3)], \
        "HINT: Lesson 5.5, counterexample 2. The draft is fixed, the accept ratio is not."


@settings(max_examples=100, deadline=None)
@given(dists, dists)
def test_identity_for_any_pair(p, q):
    assert emitted_distribution(p, q) == p, f"p={p}, q={q}. {HRES}"


@pytest.mark.parametrize("gamma", [1, 2])
def test_joint_equals_target_exactly(gamma):
    joint = enumerate_joint(P, P2, Q, Q2, gamma)
    assert len(joint) == 9 and sum(joint.values()) == 1, "HINT: every path must end somewhere, once."
    for (a, b), got in joint.items():
        assert got == P[a] * P2[a][b], f"pair {(a, b)} has probability {got}. {HJOINT}"


@settings(max_examples=40, deadline=None)
@given(st.lists(dists, min_size=8, max_size=8), st.sampled_from([1, 2]))
def test_joint_for_random_tables(d, gamma):
    joint = enumerate_joint(d[0], d[1:4], d[4], d[5:8], gamma)
    assert all(joint[a, b] == d[0][a] * d[1 + a][b] for a, b in joint), HJOINT


def test_target_resampling_fails_the_joint_check():
    marginal, conditional = {}, {}
    for gamma in (1, 2):
        joint = enumerate_joint(P, P2, Q, Q2, gamma, resample="target")
        assert sum(joint.values()) == 1, "HINT: the wrong rule is still a distribution, which is why it hides."
        marginal[gamma] = [sum(joint[a, b] for b in range(3)) for a in range(3)]
        conditional[gamma] = [joint[0, b] / marginal[gamma][0] for b in range(3)]
        assert marginal[gamma] == [F(4, 10), F(32, 100), F(28, 100)], \
            "HINT: position 1 must show the published wrong distribution."
    assert conditional[2] == emitted_distribution(P2[0], Q2[0], resample="target"), \
        "HINT: with gamma = 2, position 2 is always a drafted position. Apply the same rule there."
    # With gamma = 1, x1 = a arrives half by acceptance (then position 2 is the bonus token).
    want = [(P2[0][b] + conditional[2][b]) / 2 for b in range(3)]
    assert conditional[1] == want, "HINT: after an accepted draft with gamma = 1, who emits position 2?"


def test_verify_follows_one_cycle_by_hand():
    p_rows, q_rows = [P, P2[2], P2[0]], [Q, Q2[2]]
    assert verify([2, 1], p_rows, q_rows, [0.3, 0.9], 0.5) == ([2, 1, 0], 2), \
        "HINT: both accepted, so the last token comes from the target after both drafts."
    assert verify([2, 1], p_rows, q_rows, [0.4, 0.0], 0.8) == ([1], 0), \
        "HINT: the second draft was conditioned on a rejected token."
    out, n = verify([0, 2], [P, P2[0], P], [Q, Q2[0]], [0.99, 0.25], 0.99)
    assert (out, n) == ([0, 0], 1), "HINT: accept needs u strictly below the probability; then use which residual?"
