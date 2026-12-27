"""BREAK: starter/bugged_agent.py learns the maze, counts its updates correctly, and is wrong.

Measure it, find the cause, and fix it in place. These tests do not use your other files.
"""
import numpy as np

from bugged_agent import ArrayDyna
from gridworld import Grid
from runner import train

TWO_EXITS = ["g...S.............G"]   # 0.3 after 4 moves, or 1.0 after 14 moves
GAMMA = 0.95
HINT = ("HINT: write down the largest return that any policy can earn from any state here, and compare it "
        "with the learned values. Then vary n_planning and see which kind of update creates the difference.")


def learned(n_planning):
    env = Grid(TWO_EXITS, seed=5)
    agent = ArrayDyna(env.n_states, 4, n_planning, alpha=0.2, gamma=GAMMA, epsilon=1.0, seed=5)
    train(agent, env, 12_000)
    return env, agent


def test_two_exit_world():
    for n in (0, 10):
        env, agent = learned(n)
        top = float(np.max(agent.Q))
        assert top <= 1.0 + 1e-6, f"n_planning={n}: largest learned value {top:.2f}. {HINT}"
        got, best = env.greedy_return(agent.Q, GAMMA), env.best_return(GAMMA)
        assert got >= 0.95 * best, f"n_planning={n}: real return {got:.3f}, best possible {best:.3f}. {HINT}"


def test_repaired_agent_still_plans():
    agent = ArrayDyna(4, 1, 200, seed=0)
    for step in [(0, 0, 0.0, 1, False), (1, 0, 0.0, 2, False), (2, 0, 1.0, 0, True)]:
        agent.learn(*step)
    assert agent.updates == 3 * 201, "HINT: the repair must keep the imagined updates."
    assert agent.Q[0][0] > 0.5, "HINT: 200 imagined updates should carry the reward back to state 0. What stops them?"
