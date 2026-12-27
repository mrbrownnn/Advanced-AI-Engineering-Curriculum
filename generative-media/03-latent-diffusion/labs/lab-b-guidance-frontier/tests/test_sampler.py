import numpy as np
import pytest

from sampler import sample
from toy_world import DIM, World, alignment, allowed_modes, decode, schedule, tokenize

RED, YELLOW = tokenize("red stripes"), tokenize("yellow")
START = np.random.default_rng(3).standard_normal((5, DIM))


class ConstantWorld:
    """Predicts a fixed noise vector per condition, so the sampler has a closed-form answer."""

    def __init__(self):
        self.calls = []

    def value(self, ids):
        return 0.3 * np.sin(np.arange(DIM) * (1 + allowed_modes(ids) @ np.arange(1, 13)))

    def denoise(self, z, abar, masks):
        self.calls.append((len(z), abar))
        assert len(masks) == len(z), "HINT: one condition per latent row."
        assert np.allclose(z[: len(START)], z[-len(START):]), "HINT: both branches see the same noisy latent."
        return np.stack([0.3 * np.sin(np.arange(DIM) * (1 + m @ np.arange(1, 13))) for m in masks])


def closed_form(eps, steps):
    first = schedule(steps)[0]
    return (START - np.sqrt(1 - first) * eps) / np.sqrt(first)


@pytest.mark.parametrize("w,neg", [(1, ()), (0.5, ()), (4, ()), (4, YELLOW), (1, YELLOW)])
def test_guided_trajectory(w, neg):
    world, keep = ConstantWorld(), START.copy()
    out = sample(world, RED, w, 10, START, negative_ids=neg)
    c, u = world.value(RED), world.value(neg)
    eps = c if w <= 1 else u + w * (c - u)
    assert np.allclose(out, closed_form(eps, 10), atol=1e-6), \
        "HINT: which rows are conditional, and which condition does the other branch get?"
    assert np.array_equal(START, keep), "HINT: the caller reuses the starting noise. Work on a copy."


@pytest.mark.parametrize("w,rows", [(1, 5), (3, 10)])
def test_cost_and_time_steps(w, rows):
    world = ConstantWorld()
    sample(world, RED, w, 10, START)
    assert [c[0] for c in world.calls] == [rows] * 10, "HINT: one batched call per step, 2N rows only with guidance."
    assert np.allclose([c[1] for c in world.calls], schedule(10)[:-1]), "HINT: the denoiser needs the current noise level."


def test_rescale_is_applied_inside_the_loop():
    plain, scaled = (sample(ConstantWorld(), RED, 6, 10, START, phi=p) for p in (0.0, 1.0))
    c = ConstantWorld().value(RED)
    u = ConstantWorld().value(())
    g = u + 6 * (c - u)
    assert not np.allclose(plain, scaled), "HINT: phi has no effect."
    assert np.allclose(scaled, closed_form(g * c.std() / g.std(), 10), atol=1e-6), \
        "HINT: match the conditional prediction, not the unconditional one."
    assert np.allclose(sample(ConstantWorld(), RED, 1, 10, START, phi=1.0), sample(ConstantWorld(), RED, 1, 10, START)), \
        "HINT: without guidance there is nothing to rescale."


def test_real_world_follows_the_prompt():
    noise = np.random.default_rng(4).standard_normal((64, DIM))
    score = {w: alignment(decode(sample(World(), RED, w, 20, noise)), RED).mean() for w in (1, 5)}
    other = alignment(decode(sample(World(), tokenize("blue"), 5, 20, noise)), RED).mean()
    assert score[5] > score[1] > 0.6 and other < 0.2, f"scores {score}, other prompt {other:.2f}. HINT: is the prompt used?"
