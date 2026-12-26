import pytest
import torch

from comm import run_processes, run_threads
from tp_layers import ColumnParallelLinear, RowParallelLinear, shard_range
from toy_model import ParallelModel, Shape, full_step, make_weights

torch.set_num_threads(1)
G = torch.Generator().manual_seed(0)
W, B = torch.randn(8, 12, generator=G, dtype=torch.float64), torch.randn(8, generator=G, dtype=torch.float64)
X = torch.randn(5, 12, generator=G, dtype=torch.float64)
FULL = X @ W.T + B
close = dict(rtol=0, atol=1e-12)


def test_shard_range():
    assert [shard_range(8, 4, r) for r in range(4)] == [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8)]
    with pytest.raises(ValueError):
        shard_range(8, 3, 0)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_column_parallel(n):
    def work(g):
        layer = ColumnParallelLinear(W, B, g)
        assert layer.weight.shape == (8 // n, 12), \
            f"HINT: local weight is {tuple(layer.weight.shape)}. An (out, in) weight splits on out_features."
        return layer(X), list(g.log)
    out = run_threads(n, work)
    assert torch.allclose(torch.cat([y for y, _ in out], -1), FULL, **close), "HINT: does each rank use its own bias part?"
    assert not any(log for _, log in out), "HINT: a column-parallel layer without gather_output does not communicate."


@pytest.mark.parametrize("n", [1, 2, 4])
def test_column_parallel_gather(n):
    out = run_threads(n, lambda g: (ColumnParallelLinear(W, B, g, gather_output=True)(X), list(g.log)))
    assert all(torch.allclose(y, FULL, **close) for y, _ in out), "HINT: every rank needs the full output."
    assert all(len(log) == (n > 1) for _, log in out), "HINT: one all-gather, and none for a single rank."


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("parallel", [True, False])
def test_row_parallel(n, parallel):
    def work(g):
        layer = RowParallelLinear(W, B, g, input_is_parallel=parallel)
        assert layer.weight.shape == (8, 12 // n), "HINT: a row-parallel layer splits the input features."
        x = X[..., shard_range(12, n, g.rank)] if parallel else X
        return layer(x), list(g.log)
    out = run_threads(n, work)
    for y, log in out:
        error = (y - FULL).abs().max().item()
        assert error < 1e-12, f"HINT: error {error:.3g}. Compare it with (n-1) * bias."
        assert [op for op, _ in log] == ["all_reduce"] * (n > 1), "HINT: one all-reduce, and none for a single rank."


@pytest.mark.parametrize("n", [2, 4])
def test_model_parity_and_communication_count(n):
    s = Shape()
    weights = make_weights(s, seed=1)
    x = torch.randn(s.batch, s.d_model, generator=torch.Generator().manual_seed(2), dtype=torch.float64)

    def work(g):
        return ParallelModel(s, weights, g).step(x), list(g.log)
    want = full_step(s, weights, x)
    for y, log in run_threads(n, work):
        assert torch.allclose(y, want, rtol=0, atol=1e-10), "HINT: test one layer type alone first."
        assert log == [("all_reduce", s.batch * s.d_model * 8)] * (2 * s.layers), \
            "HINT: two all-reduces per layer, each of batch * d_model values, and no all-gather."


def test_kv_heads_limit_the_degree():
    s = Shape()     # 8 query heads, 4 KV heads
    with pytest.raises(ValueError):
        run_threads(8, lambda g: ParallelModel(s, make_weights(s, 1), g))


def _gloo_error(group):
    s = Shape()
    weights = make_weights(s, seed=1)
    x = torch.randn(s.batch, s.d_model, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    return (ParallelModel(s, weights, group).step(x) - full_step(s, weights, x)).abs().max().item()


def test_parity_between_two_real_processes():
    shard_range(8, 2, 0)    # fail here, with a hint, before any process starts
    ColumnParallelLinear(W, B, type("One", (), {"size": 1, "rank": 0})())
    RowParallelLinear(W, B, type("One", (), {"size": 1, "rank": 0})())
    assert max(run_processes(2, _gloo_error)) < 1e-10, "HINT: threads pass but processes fail? Look for shared state."
