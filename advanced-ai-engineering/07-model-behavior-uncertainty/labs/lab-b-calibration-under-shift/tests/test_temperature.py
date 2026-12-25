import numpy as np
import pytest

import temperature as tp


def world(n, scale, seed):
    """Labels follow softmax(u); the model reports scale * u, so the right T is `scale`."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 4)) * 2
    return scale * u, (u + rng.gumbel(size=u.shape)).argmax(1)


def test_lesson_softmax_numbers():
    for T, want in ((1, (0.665, 0.245, 0.090)), (2, (0.506, 0.307, 0.186)), (0.5, (0.867, 0.117, 0.016))):
        assert tp.softmax([2, 1, 0], T) == pytest.approx(want, abs=1e-3), "HINT: Divide the logits by T, then apply softmax."


def test_softmax_is_safe():
    p = tp.softmax([[1000.0, 999.0], [-1000.0, -1000.0]])
    assert np.isfinite(p).all() and p.sum(1) == pytest.approx([1, 1]), "HINT: Shift each row by its maximum first."
    with pytest.raises(ValueError):
        tp.softmax([1.0, 2.0], 0)


def test_temperature_keeps_the_answer():
    z, _ = world(500, 2.0, 0)
    base = tp.answer_confidence(z)
    for T in (0.3, 5.0):
        pred, q = tp.answer_confidence(z, T)
        assert (pred == base[0]).all(), "HINT: Dividing by a positive number keeps the order."
        assert ((q > base[1]) == (T < 1)).all(), "HINT: T < 1 sharpens and T > 1 flattens."


def test_class_nll():
    assert tp.class_nll([[2, 1, 0]], [1], 1.0) == pytest.approx(-np.log(0.2447), abs=1e-3), "HINT: Charge -ln of the TRUE class probability."
    assert tp.class_nll([[2000.0, 0.0]], [1], 1.0) == pytest.approx(2000), "HINT: exp then log turns this into infinity. Stay in log space."


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
def test_fit_recovers_the_known_temperature(scale):
    z, y = world(20_000, scale, 5)
    T = tp.fit_temperature(z, y)
    assert T == pytest.approx(scale, rel=0.05), f"T={T:.3f}, wanted about {scale}. HINT: Fit against the true labels, not the model's own answers."
    assert tp.class_nll(z, y, T) <= min(tp.class_nll(z, y, T * 1.03), tp.class_nll(z, y, T / 1.03)), "HINT: T should sit at the bottom of the NLL curve."


def test_sequence_score():
    short, long = np.log([0.9, 0.8]), np.log([0.9, 0.8, 0.7, 0.9])
    got = [tp.sequence_logprob(t, norm) for norm in (False, True) for t in (short, long)]
    assert got == pytest.approx([-0.3285, -0.7906, -0.1643, -0.1977], abs=1e-3), "HINT: Two spellings of one correct answer, four different scores."


def test_split_by_unit():
    units = np.repeat(np.arange(100), 5)[np.random.default_rng(0).permutation(500)]
    parts = tp.split_by_unit(units, {"cal": 0.3, "test": 0.7}, seed=1)
    assert sorted(np.concatenate(list(parts.values()))) == list(range(500)), "HINT: Every item belongs to exactly one part."
    owners = {k: set(units[v]) for k, v in parts.items()}
    assert not owners["cal"] & owners["test"], "HINT: One user in both parts leaks their difficulty into the test."
    assert (len(owners["cal"]), len(owners["test"])) == (30, 70), "HINT: The fractions count units, not items."
    again = tp.split_by_unit(units, {"cal": 0.3, "test": 0.7}, seed=1)
    other = tp.split_by_unit(units, {"cal": 0.3, "test": 0.7}, seed=2)
    assert set(again["cal"]) == set(parts["cal"]) != set(other["cal"]), "HINT: Shuffle units with the given seed."
    with pytest.raises(ValueError):
        tp.split_by_unit(units, {"cal": 0.3, "test": 0.3}, seed=1)
