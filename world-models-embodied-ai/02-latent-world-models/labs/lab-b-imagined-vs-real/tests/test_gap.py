"""Matched comparison, replay, first divergence, visits, and one short full run."""
import pytest
import torch

from arena import Arena, start_states
from behavior import rollout
from gap import first_divergence, matched_returns, replay, visit_fraction
from loop import Config, run
from nets import Policy


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


class Copy:
    """A world model with exact dynamics and a reward error where x > edge."""
    def __init__(self, env, error=0.0, edge=-9.0):
        self.env, self.error, self.edge = env, error, edge

    def step(self, state, action):
        nxt, reward = self.env.step(state, action)
        return nxt, reward + self.error * (nxt[..., 0] > self.edge)


class Right:
    def act(self, state, gen=None):
        assert gen is None, "HINT: compare the most likely actions, so that no sampling noise enters the gap."
        return torch.ones(state.shape[:-1], dtype=torch.long)


def test_gap_is_exactly_the_model_error():
    env, start = Arena("goal"), start_states(3, 4, gen())
    imagined, real, _, _ = matched_returns(Copy(env), env, Policy(3, gen(1)), start)
    assert imagined.shape == real.shape == (3, 4) and torch.equal(imagined, real), "HINT: a perfect model has no gap."
    imagined, real, dream, true = matched_returns(Copy(env, 0.1), env, Right(), start, 20)
    assert torch.allclose(imagined - real, torch.full((3, 4), 2.0), atol=1e-4), "HINT: sum over steps, do not average."
    assert torch.equal(dream[0][0], true[0][0]), "HINT: same start states."
    assert torch.allclose(true[2].sum(0), real), "HINT: the second result is the environment's."


def test_policy_acts_on_the_state_it_would_really_see():
    class Drift(Copy):
        def step(self, state, action):
            nxt, reward = super().step(state, action)
            return nxt - 0.3, reward

    class Switch:
        def act(self, state, gen=None):
            return (state[..., 0] < 0).long()             # move right only while x < 0
    env, start = Arena("goal"), torch.full((1, 1, 2), -0.5)
    _, _, dream, true = matched_returns(Drift(env), env, Switch(), start, 10)
    assert dream[1].sum() == 10 and true[1].sum() == 4, "HINT: do not reuse imagined actions in the environment."


def test_replay_and_first_divergence():
    env, start = Arena("goal"), torch.tensor([[[-0.8, -0.5], [-0.2, -0.5]]])
    _, actions, real = rollout(env.step, Right(), start, 6)
    predicted = replay(Copy(env, 0.5, edge=0.0), start, actions)
    assert predicted.shape == real.shape == (6, 1, 2)
    assert first_divergence(predicted, real, 0.2).tolist() == [[5, 1]], "HINT: the first step index beyond tolerance."
    assert first_divergence(predicted, real, 0.6).tolist() == [[6, 6]], "HINT: never means T, not 0."
    assert first_divergence(-predicted, -real, 0.2).tolist() == [[5, 1]], "HINT: errors in both directions count."


def test_visit_fraction():
    states = torch.tensor([[0.6, 0.6], [0.6, 0.0], [0.6, 0.6], [0.5, 1.0], [0.4, 0.6]]).view(5, 1, 1, 2)
    states = torch.cat([states, torch.zeros(5, 1, 1, 2)], 1)
    assert visit_fraction(states, (0.5, 0.5), (1.0, 1.0)).tolist() == [0.5, 0.0], \
        "HINT: skip the start, include the border, need both axes, one number per member."


def test_short_run_improves_the_policy():
    _, _, buffer, rows = run(Config(rounds=3, updates=40, members=4, horizon=10))
    assert buffer[0].shape == (4, 3 * 4 * 30, 2) and len(rows) == 12
    mean = lambda r, key: sum(x[key] for x in rows if x["round"] == r) / 4
    assert mean(2, "real") > mean(0, "real") + 1, f"{rows}. HINT: check the sign of the advantage and of the actor loss."
