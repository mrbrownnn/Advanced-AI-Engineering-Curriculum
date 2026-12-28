import numpy as np
import pytest
import torch

from patches import (KERNELS, dropped_fraction, embedding_params, grid_shape, patchify, resize_positions, serve_plan)
from tiny_vit import load


def ramp(rows, cols):
    """A table whose two dimensions hold each patch's own row and column."""
    r, c = np.mgrid[:rows, :cols]
    return torch.from_numpy(np.stack([r, c], -1).reshape(-1, 2)).float()


def test_lesson_grids():
    assert grid_shape(336, 336, 14) == (24, 24) and grid_shape(500, 230, 16) == (31, 14), "HINT: whole patches only."
    assert dropped_fraction(230, 230, 16) == pytest.approx(0.051, abs=5e-4), "HINT: 6 px on each axis, not 6 / 230."
    assert dropped_fraction(224, 224, 16) == 0, "HINT: 224 divides by 16."


def test_lesson_parameters():
    assert embedding_params(224, 224, 16, 768, 1, True) == (590_592, 151_296), "HINT: ViT-B/16 at 224 with bias."
    assert embedding_params(336, 336, 14, 1024, 1, False) == (602_112, 590_848), "HINT: CLIP L/14 at 336, no bias."


@pytest.mark.parametrize("h,w", [(56, 56), (61, 40), (24, 71)])
def test_patchify_equals_the_convolution(h, w):
    torch.manual_seed(0)
    x = torch.randn(2, 3, h, w)
    for name in ("toy-clip", "toy-siglip"):
        conv = load(name).conv
        want = conv(x).flatten(2).transpose(1, 2)
        got = patchify(x, 8) @ conv.weight.flatten(1).T + (0 if conv.bias is None else conv.bias)
        assert got.shape == want.shape and torch.allclose(got, want, atol=1e-5), \
            "HINT: same shape is not enough. Feed an image whose pixels hold their own coordinates and read the order."


def test_prefix_rows_are_untouched_and_first():
    table = torch.cat([torch.full((2, 2), 99.0), ramp(4, 4)])
    for kernel in KERNELS:
        out = resize_positions(table, (6, 6), kernel, prefix=2)
        assert out.shape == (38, 2) and (out[:2] == 99).all(), "HINT: split the prefix off, then put it back in front."
        assert out[2:].max() < 5, "HINT: prefix values leaked into the patch rows."


@pytest.mark.parametrize("kernel", KERNELS)
def test_rows_stay_rows(kernel):
    out = resize_positions(ramp(6, 6), (9, 9), kernel, 0).reshape(9, 9, 2)
    assert (out[-1, :, 0] > 4).all() and (out[0, :, 0] < 1).all(), "HINT: dimension 0 holds the row. It must grow downwards."
    assert (out[:, -1, 1] > 4).all() and (out[:, 0, 1] < 1).all(), "HINT: dimension 1 holds the column."


def test_kernels_place_samples_differently():
    a, b, z = (resize_positions(ramp(8, 8), (16, 16), k, 0).reshape(16, 16, 2)[:, 0, 0] for k in KERNELS)
    assert z[0] == 0 and z[-1] == 7 and float(z[3]) == pytest.approx(1.4, abs=1e-5), \
        "HINT: scipy's zoom puts the first and last samples on the old corners."
    assert float(a[3]) == pytest.approx(1.25, abs=0.06) and float(b[3]) == pytest.approx(1.25, abs=0.01), \
        "HINT: align_corners=False maps new centre j to (j + 0.5) / 2 - 0.5."


@pytest.mark.parametrize("kernel,peak", [("bicubic", 0.87890625), ("bicubic-aa", 0.8671875)])
def test_the_antialias_flag_matters_when_stretching_too(kernel, peak):
    table = torch.zeros(81, 1)
    table[40] = 1
    out = resize_positions(table, (18, 18), kernel, 0)
    assert float(out.max()) == pytest.approx(peak ** 2, abs=1e-5), \
        "HINT: PyTorch uses two different cubic curves. The antialias flag selects one of them."


def test_non_square_grids():
    out = resize_positions(ramp(3, 5), (6, 10), "bicubic-aa", 0, old_grid=(3, 5)).reshape(6, 10, 2)
    assert float(out[5, 0, 0]) > 1.9 and float(out[0, 9, 1]) > 3.9, "HINT: old_grid is (rows, columns)."
    assert resize_positions(ramp(4, 4), (3, 7), "bicubic", 0).shape == (21, 2), "HINT: the new grid may be non-square."


@pytest.mark.parametrize("args", [((4, 4), "bicubic", 0), ((4, 4), "nearest", 1), ((4, 6), "linear-zoom", 1)])
def test_bad_requests_raise(args):
    table = torch.zeros(10, 2)
    with pytest.raises(ValueError):
        resize_positions(table, *args)
        pytest.fail("HINT: 10 rows with prefix 0 is no square; the kernel must be known; linear-zoom is square only.")


@pytest.mark.parametrize("h,w,library,flag,want", [
    (224, 224, "transformers", False, "table"), (384, 384, "transformers", False, "raise"),
    (384, 384, "transformers", True, "resize"), (225, 225, "transformers", False, "raise"),
    (225, 225, "transformers", True, "table"), (112, 448, "transformers", True, "resize"),
    (384, 384, "timm", True, "raise"), (225, 225, "timm", False, "raise"), (224, 224, "timm", False, "table")])
def test_serve_plan(h, w, library, flag, want):
    got = serve_plan(h, w, 224, 16, library, flag)
    assert got == want, f"HINT: {library}, {h} x {w}, flag {flag}: not {got!r}. Compare patch COUNT and h == w, as the trace does."


def test_serve_plan_unknown_library():
    with pytest.raises(ValueError):
        serve_plan(224, 224, 224, 16, "other")
        pytest.fail("HINT: do not guess for a library you did not read.")
