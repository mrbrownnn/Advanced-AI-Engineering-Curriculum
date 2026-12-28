"""Patch grids and position tables (Lessons 1.3 and 1.5).

You write the bodies. Images are (B, C, H, W) tensors. A position table is (prefix + N, D), prefix rows first,
then the patches in reading order (row by row).
"""
from __future__ import annotations

import torch  # noqa: F401
from scipy import ndimage  # noqa: F401

KERNELS = ("bicubic", "bicubic-aa", "linear-zoom")


def grid_shape(h, w, patch):
    """(rows, columns) of full patches. Remainder pixels do not count."""
    raise NotImplementedError("HINT: Lesson 1.3, the floor formula.")


def dropped_fraction(h, w, patch):
    """Share of the image's pixels that no patch covers."""
    raise NotImplementedError("HINT: 230 px with P = 16 loses about 5% of the pixels.")


def patchify(x, patch):
    """(B, C, H, W) -> (B, N, C * patch * patch), without a convolution.

    Patches in reading order. Inside a patch: channel first, then row, then column. That is the layout of a
    Conv2d weight, so `patchify(x) @ weight.flatten(1).T` must equal the convolution. Drop remainder pixels.
    """
    raise NotImplementedError("HINT: cut the remainder, split H and W into (grid, patch), move axes, then flatten.")


def embedding_params(h, w, patch, dim, prefix, bias, channels=3):
    """(patch projection parameters, position table entries)."""
    raise NotImplementedError("HINT: only one of the two depends on h and w.")


def resize_positions(table, new_grid, kernel, prefix, old_grid=None):
    """A position table for `new_grid` = (rows, columns), with the prefix rows unchanged.

    kernel  "bicubic"      torch interpolate, align_corners=False, no antialias    (as in transformers)
            "bicubic-aa"   the same call with antialias=True                       (as in timm)
            "linear-zoom"  scipy.ndimage.zoom, order=1                             (as in big_vision)
    old_grid: (rows, columns) of the trained table. None means square.
    ValueError: the patch rows do not fill the old grid; an unknown kernel; "linear-zoom" on a non-square grid.
    Use the named library calls. Do not write your own kernel.
    """
    raise NotImplementedError("HINT: Lesson 1.5, four steps. Which axis of the reshaped table is D, and where does the call want it?")


def serve_plan(h, w, train_size, patch, library, interpolate=False):
    """What the library does with an (h, w) input: "table", "resize" or "raise".

    "table": the trained position table is used unchanged. "resize": it is interpolated. "raise": an error.
    library: "transformers" (ViT; `interpolate` is its interpolate_pos_encoding flag) or "timm" (strict size,
    `interpolate` has no effect). Any other name raises ValueError.
    """
    raise NotImplementedError("HINT: read the code trace in Lesson 1.5. There is an early return.")
