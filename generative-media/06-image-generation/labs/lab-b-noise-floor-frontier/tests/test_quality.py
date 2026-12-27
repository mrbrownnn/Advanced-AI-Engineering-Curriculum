"""FID against closed forms and invariances."""
import numpy as np
import pytest

from quality import fid, frechet, gaussian_stats, real_floor, wins_needed, within_floor

RNG = np.random.default_rng(0)


def random_cov(rng, d=5):
    a = rng.normal(size=(d, d))
    return a @ a.T + 0.1 * np.eye(d)


def test_one_dimensional_examples():
    one = lambda s: np.array([[s**2]])
    m = np.array
    assert frechet(m([0.0]), one(1), m([0.3]), one(1)) == pytest.approx(0.09), "HINT: the mean term is squared."
    assert frechet(m([0.0]), one(1), m([0.0]), one(0.5)) == pytest.approx(0.25), "HINT: Sigma is a variance."


def test_diagonal_closed_form_and_symmetry():
    s, t = np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.5, 3.0])
    z = np.zeros(3)
    assert frechet(z, np.diag(s**2), z, np.diag(t**2)) == pytest.approx(((s - t) ** 2).sum())
    a, b = random_cov(RNG), random_cov(RNG)
    z = np.zeros(5)
    assert frechet(z, a, z, b) == pytest.approx(frechet(z, b, z, a)), "HINT: a distance is symmetric."
    assert frechet(z, a, z, a) == pytest.approx(0, abs=1e-5)


def test_covariances_that_do_not_commute():
    """B is made from A by a known optimal map M, so the distance has a closed form: Tr((I - M) A (I - M))."""
    for _ in range(5):
        a, m = random_cov(RNG), random_cov(RNG)
        d = np.eye(5) - m
        z = np.zeros(5)
        assert frechet(z, a, z, m @ a @ m) == pytest.approx(np.trace(d @ a @ d), rel=1e-6), \
            "HINT: the root is of the matrix product. An elementwise root, or a product of diagonals, is not enough."


def test_rank_deficient_covariance_is_finite():
    x = RNG.normal(size=(4, 8))
    got = fid(x, x)
    assert np.isfinite(got) and abs(got) < 1e-5, "HINT: rounding can make a zero eigenvalue slightly negative."


def test_gaussian_stats():
    x = np.array([[1.0], [2.0], [6.0]], dtype=np.float16)
    mu, cov = gaussian_stats(x)
    assert cov.shape == (1, 1) and mu[0] == pytest.approx(3) and cov[0, 0] == pytest.approx(7), \
        "HINT: divide by N - 1 and keep the matrix shape."


def test_fid_ignores_order_and_rotation():
    a, b = RNG.normal(size=(300, 5)), RNG.normal(size=(300, 5)) @ random_cov(RNG)
    q = np.linalg.qr(RNG.normal(size=(5, 5)))[0]
    assert fid(a[::-1], b) == pytest.approx(fid(a, b))
    assert fid(a @ q, b @ q) == pytest.approx(fid(a, b)), "HINT: rotating both feature sets changes nothing."


def test_floor_is_biased_and_shrinks():
    real = RNG.normal(size=(8000, 8))
    floors = {n: real_floor(real, n, 20) for n in (200, 800, 3200)}
    means = [f.mean() for f in floors.values()]
    assert all(len(f) == 20 for f in floors.values()) and means[0] > means[1] > means[2] > 0
    assert means[0] / means[1] == pytest.approx(4, rel=0.25), "HINT: with n >> D the bias falls like 1/n."
    assert means[0] > 2 * 8 / 200, "HINT: the mean term alone contributes 2 Tr(Sigma) / n."
    assert np.ptp(floors[200]) > 0, "HINT: split again for every repetition."


def test_floor_halves_are_disjoint():
    real = RNG.normal(size=(400, 8))
    assert real_floor(real, 200, 20).mean() > 0.19, \
        "HINT: real-vs-real is too small. Do your two subsets share images?"
    with pytest.raises(ValueError):
        real_floor(real, 201, 1)
    assert np.array_equal(real_floor(real, 50, 3, seed=4), real_floor(real, 50, 3, seed=4)), "HINT: use the seed."


def test_within_floor_uses_spread_not_level():
    floor = np.linspace(1.0, 1.1, 101)                   # level 1.05, spread 0.095
    assert within_floor(2.00, 2.09, floor) and within_floor(2.09, 2.00, floor)
    assert not within_floor(2.0, 2.5, floor), "HINT: 0.5 is below the floor's level but far above its spread."


def test_wins_needed():
    assert wins_needed(20) == 15 and wins_needed(6) == 6, "HINT: add the two tails of the binomial."
    assert wins_needed(5) is None, "HINT: 5 of 5 has p = 2/32."
