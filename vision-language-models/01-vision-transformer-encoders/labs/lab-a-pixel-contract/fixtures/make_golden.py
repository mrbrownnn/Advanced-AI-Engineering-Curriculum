"""Writes golden.npz: the 8-bit image that enters normalization, for 6 uploads and 2 encoders.

The instructor's reference made this file. It stands in for the output of a pinned processor.
Learners do not run it.

    LAB_IMPL=solution python make_golden.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from geometry_ops import apply_policy  # noqa: E402
from pixels import load_rgb  # noqa: E402
from scenes import upload_set  # noqa: E402
from tiny_vit import CONFIGS  # noqa: E402

np.savez_compressed(LAB / "fixtures" / "golden.npz", **{
    f"{cfg.name}/{u.name}": apply_policy(load_rgb(u), cfg.policy, cfg.size)
    for cfg in CONFIGS.values() for u in upload_set(seed=7, per_kind=1)})
