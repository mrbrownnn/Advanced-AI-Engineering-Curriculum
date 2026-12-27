"""One step, the filter, and the imagination rollout."""
import pytest
import torch

from rssm import RSSM, Config
from train import train
from world import sample_batch


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def model(**kw):
    torch.manual_seed(0)
    return RSSM(Config(**kw))


def test_probs_are_mixed_with_uniform():
    m = model()
    logits = torch.zeros(2, 32)
    logits[:, 0] = 100.0
    p = m.probs(logits)
    assert p.shape == (2, 4, 8) and torch.allclose(p.sum(-1), torch.ones(2, 4)), "HINT: softmax over classes."
    assert float(p[0, 0, 1]) == pytest.approx(0.01 / 8, rel=1e-3) and float(p[0, 0, 0]) == pytest.approx(0.99125), \
        "HINT: 99% softmax plus 1% uniform."


def test_sample_is_one_hot_with_the_right_frequencies():
    m = model()
    p = torch.tensor([0.5, 0.25, 0.125, 0.125, 1e-4, 1e-4, 1e-4, 1e-4])
    p = (p / p.sum()).expand(20000, 4, 8)
    z = m.sample(p, gen()).view(-1, 4, 8)
    assert torch.allclose(z, z.round(), atol=1e-5) and bool((z.round().sum(-1) == 1).all()), "HINT: hard forward."
    assert torch.allclose(z.mean(0), p[0], atol=0.02), f"{z.mean(0)[0]}. HINT: sample, do not take the mode."
    joint = (z[:, 0, 0] * z[:, 1, 0]).mean()
    assert float(joint) == pytest.approx(0.25, abs=0.02), "HINT: each variable needs its own random number."
    assert torch.equal(m.sample(p, gen(3)), m.sample(p, gen(3))), "HINT: draw only from the generator you are given."


def test_sample_is_straight_through():
    p = torch.full((1, 4, 8), 1 / 8, requires_grad=True)
    w = torch.arange(32.0)
    (model().sample(p, gen()) * w).sum().backward()
    assert p.grad is not None and torch.allclose(p.grad.flatten(), w), \
        "HINT: the gradient must equal that of the soft probabilities."


def test_switches():
    h, z, a = torch.randn(5, 48), torch.rand(5, 32), torch.randn(5, 3)
    m = model(deterministic=False)
    assert torch.equal(m.recurrent(h, z, a), m.recurrent(-h, z, a)), "HINT: without the path, h_{t-1} may not matter."
    assert not torch.allclose(m.recurrent(h, z, a), m.recurrent(h, z, -a)), "HINT: the action always matters."
    m = model()
    assert not torch.allclose(m.recurrent(h, z, a), m.recurrent(-h, z, a)), "HINT: the full model keeps h."
    p = model().probs(torch.randn(3, 32))
    assert torch.equal(model(stochastic=False).sample(p, gen()), p.flatten(-2)), "HINT: return the probabilities."


def test_observe_order_of_events():
    m, b = model(), sample_batch(6, 10, gen())
    s = m.observe(b.obs, b.actions, gen(1))
    assert {k: tuple(v.shape) for k, v in s.items()} == \
        {"h": (6, 10, 48), "z": (6, 10, 32), "post": (6, 10, 4, 8), "prior": (6, 10, 4, 8)}
    obs = b.obs.clone()
    obs[:, 4] += 3
    t = m.observe(obs, b.actions, gen(1))
    assert torch.equal(s["h"][:, :5], t["h"][:, :5]) and torch.equal(s["prior"][:, :5], t["prior"][:, :5]), \
        "HINT: h_t and the prior at t may not see frame t."
    assert not torch.allclose(s["post"][:, 4], t["post"][:, 4]), "HINT: the posterior at t sees frame t."
    step = m.recurrent(s["h"][:, 3], s["z"][:, 3], b.actions[:, 4])
    assert torch.allclose(step, s["h"][:, 4], atol=1e-6), "HINT: h_4 comes from (h_3, z_3) and actions[:, 4]."


def test_imagine_uses_the_prior():
    m, b = model(), sample_batch(6, 10, gen())
    s = m.observe(b.obs, b.actions, gen(1))
    h, z = m.imagine(s["h"][:, 3], s["z"][:, 3], b.actions[:, 4:], gen(2))
    assert h.shape == (6, 6, 48) and z.shape == (6, 6, 32)
    assert torch.allclose(h[:, 0], s["h"][:, 4], atol=1e-6), "HINT: the first action is applied before the first output."
    assert torch.allclose(h[:, 1], m.recurrent(h[:, 0], z[:, 0], b.actions[:, 5]), atol=1e-6), "HINT: feed your own z back."
    with torch.no_grad():                        # make prior and posterior deterministic and different
        m.prior_net[2].weight.zero_(); m.prior_net[2].bias.copy_(50.0 * (torch.arange(32) % 8 == 2))
        m.post_net[2].weight.zero_(); m.post_net[2].bias.copy_(50.0 * (torch.arange(32) % 8 == 5))
    _, z = m.imagine(s["h"][:, 3], s["z"][:, 3], b.actions[:, 4:], gen(2))
    assert z.unflatten(-1, (4, 8))[..., 2].mean() > 0.95, "HINT: imagination samples from the prior."


def test_short_training_learns():
    _, log, _ = train(Config(), seed=0, updates=120)
    assert log[-1]["recon"] < 0.6 * log[0]["recon"], f"{log}. HINT: do gradients reach the posterior through the sample?"
