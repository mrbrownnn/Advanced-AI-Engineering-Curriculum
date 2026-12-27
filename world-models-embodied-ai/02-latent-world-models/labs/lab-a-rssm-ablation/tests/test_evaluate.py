"""Shared-space metrics."""
import pytest
import torch

from evaluate import energy_score, error_by_horizon, linear_probe_r2, open_loop
from rssm import RSSM, Config
from world import sample_batch


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_open_loop_never_reads_the_future():
    torch.manual_seed(0)
    m, b = RSSM(Config()), sample_batch(8, 20, gen())
    frames, rewards = open_loop(m, b, 5, gen(1), samples=3)
    assert frames.shape == (8, 3, 15, 11) and rewards.shape == (8, 3, 15) and not frames.requires_grad
    assert not torch.equal(frames[:, 0], frames[:, 1]), "HINT: samples must be independent futures."
    b.obs[:, 5:] = 7.0
    again, _ = open_loop(m, b, 5, gen(1), samples=3)
    assert torch.equal(frames, again), "HINT: only the first `context` frames may matter."
    b.obs[:, 4] = 7.0
    assert not torch.allclose(open_loop(m, b, 5, gen(1), samples=3)[0], frames), "HINT: the last context frame counts."
    m = RSSM(Config(stochastic=False))
    before, _ = open_loop(m, b, 5, gen(1))
    b.actions[:, 5, 0] += 1
    assert not torch.allclose(open_loop(m, b, 5, gen(1))[0][:, 0, 0], before[:, 0, 0]), \
        "HINT: the first predicted frame is frame 5, and actions[:, 5] leads into it."


def test_error_by_horizon():
    target = torch.randn(4000, 3, 2, generator=gen()) * torch.tensor([1.0, 3.0])
    pred = target[:, None].repeat(1, 2, 1, 1)
    pred[:, :, 1] += 1.0
    pred[:, 0, 2] += 2.0
    e = error_by_horizon(pred, target, (1, 2, 3))
    assert e[1] == 0 and e[2] == pytest.approx(1 / 5, rel=0.1), "HINT: H = 1 is index 0. The mean variance here is 5."
    assert e[3] == pytest.approx(2 / 5, rel=0.1), "HINT: average the error over samples, not the samples themselves."


def test_energy_score_prefers_sampling_over_averaging():
    left, right = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    coin = lambda n, k, s: torch.where(torch.rand(n, k, 1, generator=gen(s)) < 0.5, left, right)
    y = coin(20000, 1, 1)[:, 0]
    sampled, averaged = energy_score(coin(20000, 4, 2), y), energy_score(torch.full((20000, 4, 2), 0.5), y)
    assert averaged == pytest.approx(0.7071, abs=1e-3), "HINT: the average is 0.707 away from both outcomes."
    assert sampled == pytest.approx(0.3536, abs=0.01), f"{sampled}. HINT: average the pairs over K * (K - 1)."
    assert energy_score(torch.zeros(3, 1, 2), torch.ones(3, 2)) == pytest.approx(2 ** 0.5), "HINT: K = 1 has no pairs."


def test_probe_is_scored_on_held_out_data():
    x = torch.randn(400, 6, generator=gen())
    x[:, 5] = 1.0                                             # a constant column must not break the solve
    y = 2 * x[:, 0] - x[:, 1] + 3
    assert linear_probe_r2(x[:200], y[:200], x[200:], y[200:]) > 0.999, "HINT: include an intercept."
    noise = torch.randn(60, 30, generator=gen(1))
    assert linear_probe_r2(noise[:35], y[:35], noise[35:], y[35:60]) < 0.1, \
        "HINT: a probe with 30 inputs fits 35 points of noise. Score it on the test set."
