"""Tiled attention against the trusted path, plus the traffic it reports."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from reference import Meter, reference_attention
from tiled_attention import dense_traffic_bytes, largest_square_tile, tiled_attention

HSEM = "HINT: find the first query row that differs. Is it the mask, the head map, or the online state?"
HIO = "HINT: list each array that crosses the slow boundary, and how many times per query tile."


def make(batch=1, heads=2, kv_heads=2, nq=7, nk=7, d=8, dtype=np.float64, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(batch, heads, nq, d)) * scale
    k, v = rng.normal(size=(2, batch, kv_heads, nk, d))
    return q.astype(dtype), k.astype(dtype), v.astype(dtype)


@settings(max_examples=60, deadline=None)
@given(nq=st.integers(1, 9), extra=st.integers(0, 6), tq=st.integers(1, 10), tk=st.integers(1, 10),
       ratio=st.sampled_from([1, 2, 4]), causal=st.booleans(), short=st.integers(0, 15), seed=st.integers(0, 99))
def test_matches_reference(nq, extra, tq, tk, ratio, causal, short, seed):
    nk = nq + extra
    q, k, v = make(batch=2, heads=4, kv_heads=4 // ratio, nq=nq, nk=nk, seed=seed, scale=3.0)
    lengths = [nk, max(0, nk - short)]
    want, want_lse = reference_attention(q, k, v, causal=causal, kv_lengths=lengths)
    got, got_lse = tiled_attention(q, k, v, tile_q=tq, tile_k=tk, causal=causal, kv_lengths=lengths)
    np.testing.assert_allclose(got, want, atol=1e-10, err_msg=HSEM)
    np.testing.assert_allclose(got_lse, want_lse, atol=1e-10, err_msg=HSEM)


def test_float32_within_declared_tolerance():
    q, k, v = make(nq=64, nk=64, d=16, dtype=np.float32, scale=10.0)
    want, _ = reference_attention(q, k, v)
    got, _ = tiled_attention(q, k, v, tile_q=16, tile_k=16)
    assert got.dtype == np.float32, "HINT: stay in the dtype of q."
    np.testing.assert_allclose(got, want, atol=2e-5, err_msg=HSEM)


@pytest.mark.parametrize("nq,nk,tq,tk", [(12, 12, 4, 4), (10, 14, 4, 3), (1, 32, 8, 8)])
def test_metered_bytes_equal_the_prediction(nq, nk, tq, tk):
    q, k, v = make(batch=2, heads=4, kv_heads=2, nq=nq, nk=nk, d=8, dtype=np.float32)
    ref, tiled = Meter(), Meter()
    reference_attention(q, k, v, meter=ref)
    tiled_attention(q, k, v, tile_q=tq, tile_k=tk, meter=tiled)
    assert set(tiled.writes) == {"O"}, f"S and P must never be written out: {dict(tiled.writes)}. {HIO}"
    assert set(tiled.reads) == {"Q", "K", "V"}, HIO
    assert tiled.writes["O"] == q.nbytes and tiled.reads["Q"] == q.nbytes, HIO
    assert dense_traffic_bytes(2, 4, nq, nk, 8, 4, tq) == (ref.total, tiled.total), HIO


def test_invisible_key_tiles_are_not_loaded():
    q, k, v = make(heads=1, kv_heads=1, nq=16, nk=16, d=8)
    m = Meter()
    tiled_attention(q, k, v, tile_q=4, tile_k=4, causal=True, meter=m)
    tile_bytes = 4 * 8 * 8
    assert m.reads["K"] == 10 * tile_bytes, \
        "HINT: with 4 query tiles, the first one can see 1 key tile and the last one can see 4."
    m = Meter()
    tiled_attention(q, k, v, tile_q=16, tile_k=4, kv_lengths=[5], meter=m)
    assert m.reads["V"] == 2 * tile_bytes, "HINT: a tile that holds only padding is not worth a load."


def test_tile_size_is_the_largest_that_fits():
    for d, item, budget in [(64, 2, 65536), (64, 4, 4096), (128, 4, 1 << 20)]:
        t = largest_square_tile(budget, d, item)
        used = [(4 * n * d + n * n + 2 * n) * item for n in (t, t + 1)]
        assert t > 0 and used[0] <= budget < used[1], \
            f"t={t} uses {used[0]} B of {budget} B; t+1 would use {used[1]} B. HINT: seven things live on chip."
    assert largest_square_tile(100, 64, 4) == 0, "HINT: when one row does not fit, the shape is unsupported."
