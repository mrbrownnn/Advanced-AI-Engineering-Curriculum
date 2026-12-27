"""Sampling, coverage, and the domain-randomization objective."""
import numpy as np
import pytest

from randomize import expected_success, sample, train, uncovered

RANGES = {"friction": (0.1, 0.6), "mass": (0.6, 1.6), "latency": (0, 3), "noise": (0.0, 1.0), "force": (20.0, 20.0)}


def test_samples_fill_every_range():
    x = sample(RANGES, 4000, np.random.default_rng(0))
    assert set(x) == set(RANGES) and all(len(v) == 4000 for v in x.values())
    for name in ("friction", "mass", "noise"):
        low, high = RANGES[name]
        counts = np.histogram(x[name], bins=5, range=(low, high))[0]
        assert counts.sum() == 4000 and counts.min() > 650, f"{name}: HINT: uniform between both ends."
    assert np.all(x["force"] == 20.0), "HINT: equal ends mean a constant."
    share = [np.mean(x["latency"] == k) for k in range(4)]
    assert sum(share) == 1 and min(share) > 0.2, f"latency shares {share}. HINT: whole numbers, both ends included."


def test_parameters_are_independent():
    x = sample(RANGES, 4000, np.random.default_rng(1))
    c = np.corrcoef([x[k] for k in ("friction", "mass", "latency", "noise")])
    assert np.abs(c - np.eye(4)).max() < 0.08, \
        "HINT: each histogram can look right while one corner, such as low friction with high latency, never occurs."


def test_uncovered():
    config = {"friction": 0.6, "mass": 1.7, "latency": 4, "noise": 0.5, "force": 9.0}
    assert uncovered(RANGES, config) == ["force", "latency", "mass"], "HINT: above, below, and on the edge all differ."


def test_expected_success():
    assert expected_success((0.8, 1.2), (0.5, 1.5), 0.95, 0.30) == pytest.approx(0.56), "HINT: Lesson WM6.3."
    assert expected_success((0.5, 1.5), (0.5, 1.5), 0.80, 0.0) == pytest.approx(0.80)
    assert expected_success((0.8, 1.2), (1.0, 2.0), 1.0, 0.0) == pytest.approx(0.2), "HINT: only part overlaps."
    assert expected_success((0.8, 1.2), (2.0, 3.0), 1.0, 0.25) == pytest.approx(0.25), "HINT: a share is never negative."


class FakeTask:
    """Return = -|gain - target(xi)|^2, so the best policy for a range is known on paper."""

    def __init__(self):
        self.calls = []

    def __call__(self, gains, params, seed):
        self.calls.append((gains.copy(), {k: v.copy() for k, v in params.items()}, seed))
        target = np.stack([params["mass"], 2 * params["friction"]], axis=1)
        return {"ret": -((gains[:, None, :] - target[None]) ** 2).sum(axis=2)}


def fit(ranges, task, seed=0, **kw):
    return train(ranges, task, seed, mean=[0.0, 0.0], std=[2.0, 2.0], generations=30, episodes=64, **kw)


def test_training_optimizes_the_average_over_the_range():
    task = FakeTask()
    got = np.mean([fit(RANGES, task, seed) for seed in range(6)], axis=0)
    assert got == pytest.approx([1.1, 0.7], abs=0.06), \
        "HINT: with a squared loss the best single policy sits at the mean of the range, not at its edge."


def test_training_protocol():
    task = FakeTask()
    a = fit(RANGES, task, population=30, elite=5)
    assert len(task.calls) == 30 and task.calls[0][0].shape == (30, 2), "HINT: one rollout call per generation."
    first, second = task.calls[0], task.calls[1]
    assert not np.array_equal(first[1]["mass"], second[1]["mass"]) and first[2] != second[2], \
        "HINT: a fixed set of episodes can be memorised. Draw new ones each generation."
    assert np.array_equal(a, fit(RANGES, FakeTask(), population=30, elite=5)), "HINT: all randomness comes from seed."
    assert not np.array_equal(a, fit(RANGES, FakeTask(), seed=1, population=30, elite=5))


def test_spread_follows_the_elite():
    task = FakeTask()
    fit({k: (np.mean(v), np.mean(v)) for k, v in RANGES.items() if k != "latency"} | {"latency": (0, 0)}, task,
        floor=0.001)
    spread = [c[0].std(axis=0).max() for c in task.calls]
    assert spread[0] > 1 and spread[-1] < 0.05, "HINT: refit the standard deviation too, then add the floor."
