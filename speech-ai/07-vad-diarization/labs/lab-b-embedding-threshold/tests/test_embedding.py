"""Pooling, margin, geometry, and EER."""
import math

import numpy as np
import pytest
import torch

from embedding import aam_logits, cos_to_distance, distance_to_cos, eer, stats_pool


def test_pooling_shape_and_values():
    x = torch.randn(3, 50, 7, dtype=torch.float64)
    out = stats_pool(x)
    assert out.shape == (3, 14), "HINT: Lesson 7.3: 1500 channels pool to 3000 numbers."
    assert torch.allclose(out[:, :7], x.mean(1)), "HINT: means come first."
    assert torch.allclose(out[:, 7:], x.std(1, unbiased=False), atol=1e-5), "HINT: divide by time, not time - 1."
    perm = torch.randperm(50)
    assert torch.allclose(stats_pool(x[:, perm]), out), "HINT: pooling forgets the order of frames."


def test_pooling_gradient_is_finite_on_constant_input():
    x = torch.ones(1, 5, 2, requires_grad=True)
    stats_pool(x).sum().backward()
    assert torch.isfinite(x.grad).all(), "HINT: the root has an infinite slope at zero. Where does the 1e-6 go?"


def test_margin_worked_example():
    out = aam_logits(torch.tensor([[0.8, 0.3, -0.5]]), torch.tensor([0]))
    assert out[0, 0].item() == pytest.approx(19.95, abs=0.01), "HINT: Lesson 7.3, step 3: add the margin to the angle."
    assert out[0, 1:].tolist() == pytest.approx([9.0, -15.0], abs=1e-4), "HINT: only the target gets the margin."
    out = aam_logits(torch.tensor([[0.1, 0.2], [0.1, 0.2]]), torch.tensor([1, 0]), margin=0.0, scale=10)
    assert out.flatten().tolist() == pytest.approx([1, 2, 1, 2], abs=1e-4)


def test_margin_is_finite_at_the_edges():
    cos = torch.tensor([[1.0, -1.0]], requires_grad=True)
    aam_logits(cos, torch.tensor([0])).sum().backward()
    assert torch.isfinite(cos.grad).all(), "HINT: arccos has infinite slope at 1 and -1. The contract says how to avoid it."


def test_distance_and_cosine():
    assert distance_to_cos(0.6) == pytest.approx(0.82) and distance_to_cos(0.8) == pytest.approx(0.68)
    u, v = np.random.default_rng(0).normal(size=(2, 8))
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    assert cos_to_distance(u @ v) == pytest.approx(np.linalg.norm(u - v)), "HINT: d^2 = 2 - 2 cos."
    assert cos_to_distance(math.cos(math.radians(20))) == pytest.approx(0.347, abs=1e-3)


def test_eer():
    assert eer([.7, .8, .9], [.1, .2, .3]) == 0.0, "HINT: separable scores have a threshold with no error."
    assert eer([.1, .2, .3], [.7, .8, .9]) > 0.6, "HINT: scores that rank backwards are worse than chance."
    assert eer([.2, .6, .7, .8], [.1, .3, .4, .65]) == pytest.approx(0.25), "HINT: one of four on each side."
    rng = np.random.default_rng(1)
    same, diff = rng.normal(2, 1, 4000), rng.normal(0, 1, 1000)
    assert eer(same, diff) == pytest.approx(0.1587, abs=0.02), \
        "HINT: two unit normals 2 apart cross at 1 sigma. Each rate has its own denominator."
