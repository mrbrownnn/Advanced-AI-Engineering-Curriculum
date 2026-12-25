"""The kernels: parity at awkward sizes, and the work they really do."""
import numpy as np
import pytest

from kernels import grid_size, run_fused, run_unfused, silu
from machine import Buffer, Machine

HEDGE = "HINT: look at the last block. Which lanes hold real elements when n is not a multiple of BLOCK?"
HSTRIDE = "HINT: logical element i is not in slot i when the buffer is strided."
HWORK = "HINT: write down each load and store for one element, before and after fusion."
CANARY = 777.0


def run(fn, n, block, stride=1, dtype=np.float32, b=0.75):
    rng = np.random.default_rng(n + block)
    x = np.full((n - 1) * stride + 1, 99.0, dtype)
    x[::stride] = rng.normal(size=n) * 4
    y = np.full((n - 1) * stride + 1, CANARY, dtype)
    m = Machine()
    bx, by = Buffer(x, stride), Buffer(y, stride)
    fn(m, bx, by, b, block)
    return m, bx, by, silu(bx.values() + dtype(b))


@pytest.mark.parametrize("fn", [run_unfused, run_fused])
@pytest.mark.parametrize("n,block", [(1, 64), (63, 64), (64, 64), (65, 64), (1000, 128), (7, 1)])
def test_parity_at_block_edges(fn, n, block):
    _, _, y, want = run(fn, n, block)
    np.testing.assert_array_equal(y.values(), want, err_msg=HEDGE)


@pytest.mark.parametrize("fn", [run_unfused, run_fused])
def test_strided_buffers_and_gaps(fn):
    _, x, y, want = run(fn, 100, 32, stride=3)
    np.testing.assert_array_equal(y.values(), want, err_msg=HSTRIDE)
    gaps = np.ones(len(y.data), bool)
    gaps[::3] = False
    assert (y.data[gaps] == CANARY).all(), f"wrote into slots between elements. {HSTRIDE}"


@pytest.mark.parametrize("fn", [run_unfused, run_fused])
def test_dtype_is_kept(fn):
    _, _, y, want = run(fn, 50, 16, dtype=np.float16)
    np.testing.assert_array_equal(y.values(), want, err_msg="HINT: is the bias added in the dtype of x?")


def test_launches_and_bytes_match_the_lesson():
    n = 4096
    before, *_ = run(run_unfused, n, 256, dtype=np.float16)
    after, *_ = run(run_fused, n, 256, dtype=np.float16)
    assert (before.launches, after.launches) == (2, 1), HWORK
    assert (before.useful_bytes, after.useful_bytes) == (4 * 2 * n, 2 * 2 * n), HWORK
    assert after.instances == grid_size(n, 256) == 16, "HINT: one instance per block."


def test_masked_lanes_move_no_bytes():
    m, *_ = run(run_fused, 65, 64)
    assert m.instances == 2 and m.useful_bytes == 2 * 65 * 4, HEDGE


def test_block_size_is_a_compile_time_parameter():
    m = Machine()
    for n in (100, 200, 300):
        x = Buffer(np.zeros(n, np.float32))
        run_fused(m, x, Buffer(np.zeros(n, np.float32)), 1.0, 64)
    assert m.compiles == 1, "HINT: reuse one block size across shapes, or every shape pays for a compile."
