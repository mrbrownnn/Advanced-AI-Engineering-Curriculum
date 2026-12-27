"""Rollouts, lambda-returns, return scale, and the two losses."""
import pytest
import torch

from arena import Arena, start_states
from behavior import actor_critic_losses, lambda_returns, return_scale, rollout
from nets import Policy, WorldModel


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


class Fixed:
    """A policy that always moves right."""
    def act(self, state, gen=None):
        assert gen is None or isinstance(gen, torch.Generator)
        return torch.ones(state.shape[:-1], dtype=torch.long)


def test_rollout_alignment():
    env, start = Arena("goal"), start_states(2, 3, gen())
    states, actions, rewards = rollout(env.step, Fixed(), start, 4)
    assert states.shape == (5, 2, 3, 2) and actions.shape == rewards.shape == (4, 2, 3)
    assert torch.equal(states[0], start), "HINT: states[0] is the start."
    assert torch.allclose(states[4, ..., 0], (start[..., 0] + 0.6).clamp(max=1)), "HINT: four moves of 0.15."
    assert torch.allclose(rewards, env.reward(states[1:])), "HINT: rewards[t] is paid at states[t + 1]."


def test_rollout_has_no_gradient_and_uses_the_generator():
    model, policy, start = WorldModel(2, gen()), Policy(2, gen(1)), start_states(2, 50, gen(2))
    states, actions, rewards = rollout(model.step, policy, start, 6, gen(3))
    assert not states.requires_grad and not rewards.requires_grad, "HINT: a rollout is data, not a graph."
    assert torch.equal(actions, rollout(model.step, policy, start, 6, gen(3))[1]), "HINT: pass gen to act()."
    assert actions.unique().numel() == 5, "HINT: with a generator the actions are sampled."


def test_lambda_return_worked_example():
    r, v = torch.tensor([1.0, 0, 2]), torch.tensor([99.0, 5, 4, 3])
    got = lambda_returns(r, torch.ones(3), v, 0.9, 0.95)
    assert got.tolist() == pytest.approx([4.8147175, 4.1985, 4.7], abs=1e-4), \
        "HINT: Lesson WM2.4 worked example. The value of the state at t is not part of the target at t."


def test_lambda_extremes_and_continue():
    r, v = torch.tensor([1.0, 0, 2]), torch.tensor([99.0, 5, 4, 3])
    one = torch.ones(3)
    assert lambda_returns(r, one, v, 0.9, 0.0).tolist() == pytest.approx([5.5, 3.6, 4.7]), "HINT: lambda 0 is one step."
    assert float(lambda_returns(r, one, v, 0.9, 1.0)[0]) == pytest.approx(1 + 0.81 * 2 + 0.729 * 3), \
        "HINT: lambda 1 is the full imagined return plus the last value."
    stop = lambda_returns(r, torch.tensor([1.0, 0.0, 1.0]), v, 0.9, 0.95)
    assert float(stop[1]) == 0.0, "HINT: after an episode ends nothing more is earned, not even a value."
    many = lambda_returns(r[:, None, None].expand(3, 2, 4), torch.ones(3, 2, 4), v[:, None, None].expand(4, 2, 4), 0.9, 0.95)
    assert many.shape == (3, 2, 4), "HINT: keep the member and batch dimensions."


def test_return_scale():
    x = torch.linspace(0, 1, 101).view(101, 1, 1) * torch.tensor([1.0, 10.0])[None, :, None]
    assert return_scale(x).tolist() == pytest.approx([0.9, 9.0], abs=1e-3), "HINT: one range per member."
    assert return_scale(x, torch.tensor([1.9, 9.0])).tolist() == pytest.approx([1.89, 9.0], abs=1e-3), \
        "HINT: the average moves by `rate` towards the new range."


class Table:
    """Logits and values that ignore the state, so gradients can be checked by hand."""
    def __init__(self, members):
        self.logits = torch.zeros(members, 1, 5, requires_grad=True)
        self.value = torch.ones(members, 1, requires_grad=True)

    def log_probs(self, s):
        return (self.logits + 0 * s[..., :1]).log_softmax(-1)

    def __call__(self, s):
        return self.value + 0 * s[..., 0]


def losses(scale, returns_value=3.0, members=2):
    t = Table(members)
    states = torch.zeros(4, members, 6, 2, requires_grad=True)
    actions = torch.full((3, members, 6), 2)
    returns = torch.full((3, members, 6), returns_value, requires_grad=True)
    actor, critic = actor_critic_losses(t, t, states, actions, returns, torch.full((members,), scale), entropy=0.0)
    return t, returns, actor, critic


def test_actor_gradient_by_hand():
    t, returns, actor, _ = losses(scale=4.0)
    g = torch.autograd.grad(actor, (t.logits, t.value, returns), allow_unused=True)
    # advantage = (3 - 1) / 4 = 0.5; d log pi(2) / d logits = one_hot(2) - 0.2
    assert g[0][0, 0].tolist() == pytest.approx([0.1, 0.1, -0.4, 0.1, 0.1]), \
        "HINT: a good action gains probability. Mean over time and batch, sum over members."
    assert all(x is None or not x.any() for x in g[1:]), "HINT: the actor loss may not train the critic or the target."


def test_small_returns_are_not_amplified():
    a, b = losses(0.4), losses(1.0)
    assert a[2].item() == pytest.approx(b[2].item()), "HINT: the divisor is max(1, S)."


def test_critic_gradient_by_hand():
    t, returns, _, critic = losses(scale=4.0)
    g = torch.autograd.grad(critic, (t.value, returns), allow_unused=True)
    assert g[0].flatten().tolist() == pytest.approx([-2.0, -2.0]), "HINT: value minus target, not scaled by S."
    assert g[1] is None or not g[1].any(), "HINT: the target is a constant."


def test_entropy_bonus_pushes_towards_uniform():
    t = Table(1)
    with torch.no_grad():
        t.logits[0, 0, 0] = 2.0
    zero = torch.zeros(3, 1, 6)
    actor, _ = actor_critic_losses(t, t, torch.zeros(4, 1, 6, 2), zero.long(), zero + 1, torch.ones(1), entropy=0.5)
    g = torch.autograd.grad(actor, t.logits)[0]
    assert g[0, 0, 0] > 0 and g[0, 0, 1] < 0, "HINT: with zero advantage the most likely action should lose probability."
