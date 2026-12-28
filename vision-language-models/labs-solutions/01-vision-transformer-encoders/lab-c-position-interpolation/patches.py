"""Patch grids and position tables (Lessons 1.3 and 1.5)."""
from __future__ import annotations

import torch
from scipy import ndimage

KERNELS = ("bicubic", "bicubic-aa", "linear-zoom")


def grid_shape(h, w, patch):
    return h // patch, w // patch


def dropped_fraction(h, w, patch):
    gh, gw = grid_shape(h, w, patch)
    return 1 - gh * gw * patch * patch / (h * w)


def patchify(x, patch):
    b, c, h, w = x.shape
    gh, gw = grid_shape(h, w, patch)
    x = x[:, :, : gh * patch, : gw * patch].reshape(b, c, gh, patch, gw, patch)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * patch * patch)


def embedding_params(h, w, patch, dim, prefix, bias, channels=3):
    gh, gw = grid_shape(h, w, patch)
    return patch * patch * channels * dim + (dim if bias else 0), (gh * gw + prefix) * dim


def resize_positions(table, new_grid, kernel, prefix, old_grid=None):
    head, rows = table[:prefix], table[prefix:]
    if old_grid is None:
        side = round(len(rows) ** 0.5)
        old_grid = (side, side)
    if old_grid[0] * old_grid[1] != len(rows):
        raise ValueError(f"{len(rows)} patch rows do not form a {old_grid} grid; is prefix={prefix} right?")
    grid = rows.reshape(*old_grid, -1)
    if kernel == "linear-zoom":
        if old_grid[0] != old_grid[1] or new_grid[0] != new_grid[1]:
            raise ValueError("this kernel supports square grids only")
        zoom = (new_grid[0] / old_grid[0], new_grid[1] / old_grid[1], 1)
        out = torch.from_numpy(ndimage.zoom(grid.numpy(), zoom, order=1))
    elif kernel in ("bicubic", "bicubic-aa"):
        out = torch.nn.functional.interpolate(grid.permute(2, 0, 1)[None], size=tuple(new_grid), mode="bicubic",
                                              align_corners=False, antialias=kernel == "bicubic-aa")[0].permute(1, 2, 0)
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    return torch.cat([head, out.reshape(new_grid[0] * new_grid[1], -1)])


def serve_plan(h, w, train_size, patch, library, interpolate=False):
    if library == "timm":
        return "table" if (h, w) == (train_size, train_size) else "raise"
    if library != "transformers":
        raise ValueError(f"unknown library {library!r}")
    if not interpolate:
        return "table" if (h, w) == (train_size, train_size) else "raise"
    gh, gw = grid_shape(h, w, patch)
    return "table" if gh * gw == (train_size // patch) ** 2 and h == w else "resize"
