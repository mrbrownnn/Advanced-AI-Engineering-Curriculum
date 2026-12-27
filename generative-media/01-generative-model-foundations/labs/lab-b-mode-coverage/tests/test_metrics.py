"""Coverage and fidelity metrics against hand-computed values."""
import math

import numpy as np
import pytest
import torch

from metrics import (best_discriminator_value, covered_modes, frechet_distance, jsd, mode_shares,
                     off_manifold_share, precision_recall)
from ring import CENTERS, STD, from_noise, noise


def test_jsd_worked_example_and_bounds():
    p, q = (0.5, 0.5), (0.9, 0.1)
    assert jsd(p, q) == pytest.approx(0.1017, abs=1e-4), "HINT: both KLs are against the average of p and q."
    assert best_discriminator_value(p, q) == pytest.approx(-1.1828, abs=1e-4), "HINT: Lesson GM1.3 worked example."
    assert best_discriminator_value(p, p) == pytest.approx(-math.log(4)), "HINT: a perfect generator."
    assert jsd((1.0, 0.0), (0.0, 1.0)) == pytest.approx(math.log(2)), \
        "HINT: disjoint supports sit at the ceiling, and the value is finite."


def test_mode_shares_use_all_samples():
    points = torch.cat([CENTERS[:1].repeat(6, 1), CENTERS[2:3] + 2.5 * STD * torch.tensor([[1.0, 0.0]]),
                        CENTERS[3:4] + 3.5 * STD * torch.tensor([[0.0, 1.0]]), torch.zeros(2, 2)])
    shares = mode_shares(points, CENTERS, STD)
    assert shares.tolist() == pytest.approx([0.6, 0, 0.1, 0, 0, 0, 0, 0]), \
        "HINT: 10 samples: 6 on mode 0, 1 inside mode 2, 1 just outside mode 3, 2 in the hole."
    assert off_manifold_share(shares) == pytest.approx(0.3), "HINT: three samples belong to no mode."
    assert covered_modes(shares) == 2 and covered_modes(shares, 0.2) == 1, "HINT: count modes, with >= min_share."


def test_exact_samples_have_a_known_off_manifold_floor():
    z = noise(200_000, torch.Generator().manual_seed(3))
    shares = mode_shares(from_noise(z), CENTERS, STD)
    assert off_manifold_share(shares) == pytest.approx(math.exp(-4.5), abs=0.0015), \
        "HINT: a 2-D Gaussian leaves exp(-9/2) of its mass outside 3 std (Euclidean distance)."


def cloud(transform, shift=(0.0, 0.0)):
    """2,000 points whose sample covariance is exactly transform @ transform.T."""
    x = np.random.default_rng(0).normal(size=(2000, 2))
    x -= x.mean(0)
    x = x @ np.linalg.inv(np.linalg.cholesky(np.cov(x, rowvar=False))).T
    return x @ np.array(transform).T + np.array(shift)


def test_frechet_worked_examples():
    unit = cloud([[1, 0], [0, 1]])
    assert frechet_distance(unit, unit) == pytest.approx(0, abs=1e-6), "HINT: a set against itself."
    assert frechet_distance(unit, cloud([[2, 0], [0, 1]], (0.5, 0))) == pytest.approx(1.25), \
        "HINT: Lesson GM1.3, 1-D FID, embedded in 2-D: mean term 0.25, covariance term 1."
    assert frechet_distance(unit, cloud([[0.1, 0], [0, 1]])) == pytest.approx(0.81), "HINT: the narrow generator."


def test_frechet_with_covariances_that_do_not_commute():
    c = math.sqrt(0.5)
    turned = [[2 * c, -c], [2 * c, c]]          # covariance diag(4, 1) turned by 45 degrees
    assert frechet_distance(cloud([[2, 0], [0, 1]]), cloud(turned)) == pytest.approx(10 - 2 * math.sqrt(20.5)), \
        "HINT: the root of a product is not the product of the roots, and not an elementwise root."


def test_precision_and_recall_by_hand():
    line = lambda *v: torch.tensor([[x, 0.0] for x in v])  # noqa: E731
    precision, recall = precision_recall(line(0, 1, 2, 10), line(2.5, 30, 31), k=1)
    assert precision == pytest.approx(1 / 3), \
        "HINT: real radii are 1, 1, 1, 8. Only 2.5 is inside a real ball. A point is not its own neighbour."
    assert recall == pytest.approx(1.0), "HINT: the ball around 2.5 reaches 30 and swallows every real point."
