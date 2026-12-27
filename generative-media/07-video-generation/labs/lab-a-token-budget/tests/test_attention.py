"""Attention patterns, checked by who can reach whom and by a slow loop on tiny inputs."""
import pytest
import torch

from attention import full_attention, impulse_reach, loglog_slope, spatial_attention, temporal_attention, time_call

T, S, D = 3, 5, 4
HAXIS = ("HINT: feed a tensor where only frame 0 is non-zero. After a temporal layer, which positions "
         "of the other frames carry information?")


def one(layer):
    return lambda x: layer(x, x, x)


def by_hand(q, k, v, allowed):
    out = torch.zeros_like(v)
    for t in range(q.shape[0]):
        for s in range(q.shape[1]):
            keys = [(a, b) for a in range(q.shape[0]) for b in range(q.shape[1]) if allowed(t, s, a, b)]
            w = torch.softmax(torch.stack([q[t, s] @ k[p] for p in keys]) / q.shape[-1] ** 0.5, 0)
            out[t, s] = sum(x * v[p] for x, p in zip(w, keys))
    return out


CASES = [(full_attention, lambda t, s, a, b: True), (spatial_attention, lambda t, s, a, b: t == a),
         (temporal_attention, lambda t, s, a, b: s == b)]


@pytest.mark.parametrize("layer,allowed", CASES, ids=["full", "spatial", "temporal"])
def test_matches_a_loop_over_allowed_pairs(layer, allowed):
    q, k, v = torch.randn(3, T, S, D, generator=torch.Generator().manual_seed(1))
    got = layer(q, k, v)
    assert got.shape == v.shape, "HINT: undo every reshape in the reverse order."
    assert torch.allclose(got, by_hand(q, k, v, allowed), atol=1e-5), f"wrong set of keys or wrong order. {HAXIS}"


@pytest.mark.parametrize("layer,_", CASES, ids=["full", "spatial", "temporal"])
def test_batch_elements_do_not_mix(layer, _):
    x = torch.randn(2, T, S, D, generator=torch.Generator().manual_seed(2))
    want = torch.stack([layer(e, e, e) for e in x])
    assert torch.allclose(layer(x, x, x), want, atol=1e-5), "HINT: leading dimensions are a batch."


@pytest.mark.parametrize("layer,allowed", CASES, ids=["full", "spatial", "temporal"])
def test_impulse_reach(layer, allowed):
    got = impulse_reach(one(layer), T, S, (0, 2))
    want = torch.tensor([[allowed(t, s, 0, 2) for s in range(S)] for t in range(T)])
    assert got.dtype == torch.bool and torch.equal(got, want), f"reach\n{got.int()}\n{HAXIS}"


def test_two_factored_layers_reach_everything():
    both = impulse_reach(lambda x: one(temporal_attention)(one(spatial_attention)(x)), T, S, (0, 2))
    assert both.all(), "HINT: space first fills frame 0, then time copies each position to the other frames."


def test_time_call_uses_the_given_clock():
    now, cost, calls = [0.0], [99, 1, 2, 30, 3, 4], []

    def fn():
        now[0] += cost[len(calls)]
        calls.append(1)

    got = time_call(fn, lambda: now[0], repeats=5)
    assert len(calls) == 6 and got == 3, "HINT: the first call warms up. One slow call must not move the summary."


def test_slope_recovers_an_exponent():
    xs = [4, 8, 16, 32]
    assert loglog_slope(xs, [7 * x ** 2 for x in xs]) == pytest.approx(2), "HINT: a power law is a line in logs."
    assert loglog_slope(xs, [0.1 * x for x in xs]) == pytest.approx(1), "HINT: a power law is a line in logs."
