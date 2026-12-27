import math

import pytest
import torch
from probes import (WeightedProbe, collapse, combine, edit_distance, error_rate, fit_scaler, layer_weights,
                    paired_interval)
from training import fit


def test_layer_weights_worked_numbers():
    assert layer_weights(torch.zeros(13))[4].item() == pytest.approx(1 / 13), "HINT: equal scalars, equal weights."
    w = torch.zeros(13)
    w[6] = w[7] = 2
    pi = layer_weights(w)
    assert pi[6].item() == pytest.approx(0.2866, abs=1e-4) and pi[0].item() == pytest.approx(0.0388, abs=1e-4), \
        "HINT: Lesson 3.6, step 2."


def test_combine():
    states = torch.stack([torch.full((2, 3, 4), v) for v in (1.0, 10.0)])
    out = combine(states, torch.tensor([0.0, math.log(3)]))
    assert out.shape == (2, 3, 4) and torch.allclose(out, torch.full((2, 3, 4), 0.25 + 7.5)), \
        "HINT: weights 1/4 and 3/4 on the layers; every other axis stays."


def test_scaler_is_per_layer_and_feature():
    g = torch.Generator().manual_seed(0)
    states = torch.randn(3, 20, 30, 5, generator=g) * torch.tensor([1.0, 100.0, 0.01])[:, None, None, None]
    states[..., 2] += 7
    mean, std = fit_scaler(states)
    assert mean.shape == std.shape == (3, 1, 1, 5), "HINT: keep the reduced axes so that the result broadcasts."
    z = (states - mean) / std
    assert z.mean((1, 2)).abs().max() < 1e-3 and (z.std((1, 2)) - 1).abs().max() < 1e-3, \
        "HINT: after scaling, every feature of every layer has mean 0 and standard deviation 1."
    constant = torch.ones(1, 2, 3, 4)
    m, s = fit_scaler(constant)
    assert torch.isfinite((constant - m) / s).all(), "HINT: a constant feature must not divide by zero."


def test_probe_starts_from_the_plain_average_and_has_the_right_shapes():
    states = torch.randn(4, 6, 10, 8, generator=torch.Generator().manual_seed(1))
    frame, pooled = WeightedProbe(4, 8, 5, pool=False), WeightedProbe(4, 8, 5, pool=True)
    assert frame(states).shape == (6, 10, 5) and pooled(states).shape == (6, 5), \
        "HINT: one answer per frame, or one per utterance."
    assert torch.allclose(frame(states), frame.linear(states.mean(0)), atol=1e-5), "HINT: w = 0 is the plain average."
    assert torch.allclose(pooled(states), pooled.linear(states.mean((0, 2))), atol=1e-5), "HINT: pool over frames."


def test_weights_can_learn():
    states = torch.randn(3, 4, 5, 6, generator=torch.Generator().manual_seed(2))
    probe = WeightedProbe(3, 6, 2, pool=False)
    probe(states)[..., 0].sum().backward()
    assert probe.w.grad is not None and probe.w.grad.abs().sum() > 0, "HINT: keep w inside the graph."


def test_probe_finds_the_only_informative_layer():
    g = torch.Generator().manual_seed(3)
    data = {}
    centres = torch.randn(12, 16, generator=g)
    for split in ("train", "test"):
        y = torch.randint(0, 12, (30, 20), generator=g)
        states = torch.randn(4, 30, 20, 16, generator=g)
        states[2] = centres[y] + 0.1 * torch.randn(30, 20, 16, generator=g)
        data[split] = {"states": states, "phone": y, "speaker": y[:, 0]}
    result = fit(data, "phone", steps=200)
    assert max(range(4), key=result["weights"].__getitem__) == 2 and result["weights"][2] > 0.6, \
        f"HINT: only layer 2 carries the label. Weights: {result['weights']}"
    assert result["error"] < 0.05, "HINT: the informative layer solves this task."


def test_collapse():
    assert collapse(torch.tensor([3, 3, 1, 1, 1, 3])) == [3, 1, 3], "HINT: a symbol may return later."
    assert collapse([]) == [], "HINT: no frames, no symbols."


@pytest.mark.parametrize("ref, hyp, want", [("kitten", "sitting", 3), ("", "ab", 2), ("abc", "", 3), ("ab", "ba", 2),
                                            ("abc", "abc", 0), ("abcd", "acd", 1), ("acd", "abcd", 1)])
def test_edit_distance(ref, hyp, want):
    assert edit_distance(ref, hyp) == want, f"HINT: check {ref!r} -> {hyp!r} by hand on a small table."


def test_error_rate_is_a_corpus_rate():
    assert error_rate([[1], [1, 2, 3, 4]], [[2], [1, 2, 3, 4]]) == pytest.approx(0.2), \
        "HINT: one edit in five reference symbols. The mean of the two rates would be 0.5."
    assert error_rate([[1, 2]], [[3, 4, 5, 6]]) == pytest.approx(2.0), "HINT: insertions count, so 1 is not a limit."


def test_paired_interval():
    mean, low, high = paired_interval([5.0, 7.0, 9.0], [4.0, 5.0, 6.0])
    assert mean == pytest.approx(2) and high - mean == pytest.approx(4.3027 / math.sqrt(3), abs=1e-3), \
        "HINT: differences 1, 2, 3 have standard deviation 1; three pairs leave 2 degrees of freedom."
    assert low == pytest.approx(2 * mean - high), "HINT: the interval is symmetric."
    for bad in (([1.0], [2.0]), ([1.0, 2.0], [1.0])):
        with pytest.raises(ValueError):
            paired_interval(*bad)
