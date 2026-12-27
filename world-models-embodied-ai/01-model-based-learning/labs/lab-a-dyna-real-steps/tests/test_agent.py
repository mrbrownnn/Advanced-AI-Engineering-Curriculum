import math
import random
from collections import Counter

from agent import DynaQ, TabularModel
from gridworld import GAP_MOVED, GAP_RIGHT, Grid
from runner import train


def test_model_is_the_empirical_frequency():
    m = TabularModel()
    for k in range(20):
        m.observe(3, 1, 0.0, 7 if k < 14 else 8, False)
    assert math.isclose(m.probability(3, 1, 7), 0.7), "HINT: N(s,a,s') / N(s,a), Lesson WM1.2."
    assert m.probability(3, 1, 9) == 0, "HINT: the pair was seen, this outcome was not."
    assert m.probability(3, 0, 7) is None, "HINT: zero visits is not probability zero. There is no estimate."
    assert m.pairs == [(3, 1)], "HINT: list each observed pair once."


def test_window_forgets_the_oldest_outcome():
    m = TabularModel(window=2)
    for s2 in (1, 2, 3):
        m.observe(0, 0, 0.0, s2, False)
    assert [m.probability(0, 0, s) for s in (1, 2, 3)] == [0, 0.5, 0.5], "HINT: keep the most recent outcomes."


def test_samples_are_uniform_over_pairs_and_follow_the_outcomes():
    m, rng = TabularModel(), random.Random(0)
    for k in range(90):
        m.observe(0, 0, 0.0, 1 if k < 60 else 2, False)
    for _ in range(10):
        m.observe(1, 0, 1.0, 5, True)
    draws = Counter(m.sample(rng) for _ in range(6000))
    assert set(draws) == {(0, 0, 0.0, 1, False), (0, 0, 0.0, 2, False), (1, 0, 1.0, 5, True)}, \
        "HINT: an imagined transition is one that was observed, including its reward and its end flag."
    assert abs(draws[1, 0, 1.0, 5, True] / 6000 - 0.5) < 0.03, "HINT: choose the pair first, whatever its visit count."
    assert abs(draws[0, 0, 0.0, 1, False] / 6000 - 1 / 3) < 0.03, "HINT: then choose the outcome by its frequency."


def test_update_rule_and_terminal_transitions():
    a = DynaQ(3, 2, 0, alpha=0.5, gamma=0.9)
    a.Q[1] = [2.0, 4.0]
    a.update(0, 0, 1.0, 1, False)
    assert math.isclose(a.Q[0][0], 0.5 * (1 + 0.9 * 4)), "HINT: the target uses the best next action."
    a.update(0, 1, 1.0, 1, True)
    assert math.isclose(a.Q[0][1], 0.5), "HINT: after the end of an episode next_state belongs to another episode."
    assert a.updates == 2, "HINT: count every value update."


def test_act_is_epsilon_greedy_with_fair_ties():
    a = DynaQ(1, 4, 0, epsilon=0.2, seed=1)
    a.Q[0] = [0.0, 1.0, 1.0, 0.0]
    n = Counter(a.act(0) for _ in range(8000))
    assert abs(n[1] / 8000 - 0.45) < 0.03 and abs(n[0] / 8000 - 0.05) < 0.02, \
        "HINT: explore over all actions with probability epsilon; otherwise split ties evenly."


def test_learn_spends_one_real_step_and_n_imagined_updates():
    for n in (0, 5):
        env = Grid(GAP_RIGHT, seed=0)
        agent = DynaQ(env.n_states, 4, n, seed=0)
        train(agent, env, 200)
        assert env.real_steps == 200 and agent.updates == 200 * (1 + n), "HINT: U = N_real (1 + n)."


def test_planning_spreads_a_reward_without_new_real_steps():
    """States 0 -> 1 -> 2 -> end. The reward arrives on the last real step."""
    path = [(0, 0, 0.0, 1, False), (1, 0, 0.0, 2, False), (2, 0, 1.0, 0, True)]
    plain, dyna = DynaQ(3, 1, 0, seed=0), DynaQ(3, 1, 200, seed=0)
    for step in path:
        plain.learn(*step)
        dyna.learn(*step)
    assert plain.Q[0][0] == 0 and dyna.Q[0][0] > 0.5, "HINT: store the new transition before you plan, then plan from the model."
    assert dyna.Q[2][0] <= 1.0 + 1e-9, "HINT: no return here can exceed 1. Does your model remember where episodes end?"


def test_values_agree_with_the_true_optimum():
    env = Grid(GAP_RIGHT, seed=3)
    agent = DynaQ(env.n_states, 4, 20, alpha=0.5, epsilon=0.3, seed=3)
    train(agent, env, 3000)
    assert math.isclose(max(agent.Q[env.start]), env.best_return(0.95), rel_tol=0.02), \
        "HINT: on a deterministic map the start value must approach the optimal return."


def test_map_change_is_silent_and_free():
    env = Grid(GAP_RIGHT, new_map=GAP_MOVED, change_at=100, seed=0)
    train(DynaQ(env.n_states, 4, 0, seed=0), env, 101)
    assert env.rows is GAP_MOVED and env.real_steps == 101
