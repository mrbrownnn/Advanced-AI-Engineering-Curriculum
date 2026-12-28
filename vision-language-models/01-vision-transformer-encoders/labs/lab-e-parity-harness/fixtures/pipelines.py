"""The reference pipeline and a candidate with one injected fault. Provided; not part of any exercise.

It uses `load_rgb` and `normalize` from Lab A (your own, or the reference with LAB_IMPL=solution).
"""
import dataclasses

import numpy as np
import torch

from geometry_ops import apply_policy
from pixels import load_rgb, normalize
from tiny_vit import CONFIGS

# fault -> the stage where it enters
FAULTS = {
    "none": None,
    "EXIF ignored": "pixels",
    "tRNS ignored": "pixels",
    "BGR": "pixels",
    "crop shifted 1 px": "geometry",
    "torch resize": "geometry",
    "no antialias": "geometry",
    "squash or crop swapped": "geometry",
    "normalized twice": "normalized",
    "no /255": "normalized",
    "other constants": "normalized",
    "other operation order": "normalized",
    "arithmetic in serving dtype": "normalized",
    "transposed positions": "tokens",
}


def normalize_as(rgb, cfg, fault, dtype):
    """(3, H, W) in the serving dtype."""
    mean, std = cfg.mean, cfg.std
    if fault == "other constants":
        other = CONFIGS["toy-siglip" if cfg.name == "toy-clip" else "toy-clip"]
        mean, std = other.mean, other.std
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)
    m, s = (torch.tensor(v, dtype=torch.float32).view(3, 1, 1) for v in (mean, std))
    if fault == "other operation order":            # one multiply and one subtract, still in FP32
        return (x.float() * (1 / (255 * s)) - m / s).to(dtype)
    if fault == "arithmetic in serving dtype":      # the reference order, but every step in the serving dtype
        return (x.to(dtype) / torch.tensor(255, dtype=dtype) - m.to(dtype)) / s.to(dtype)
    if fault == "no /255":
        return ((x.float() - m) / s).to(dtype)
    y = torch.from_numpy(np.array(normalize(rgb, mean, std)))
    if fault == "normalized twice":
        y = (y - m) / s
    return y.to(dtype)


def run(uploads, model, dtype, fault="none"):
    """One dict of stages per upload. `model` must already be in `dtype`."""
    cfg = model.cfg
    out = []
    for u in uploads:
        if fault == "EXIF ignored":
            u = dataclasses.replace(u, orientation=1)
        if fault == "tRNS ignored":
            u = dataclasses.replace(u, trns=None)
        rgb = np.ascontiguousarray(load_rgb(u))
        if fault == "BGR":
            rgb = rgb[..., ::-1]
        policy = cfg.policy
        if fault == "squash or crop swapped":
            policy = "squash" if policy == "crop" else "crop"
        backend = {"torch resize": "torch", "no antialias": "noaa"}.get(fault, "pil8")
        img = apply_policy(rgb, policy, cfg.size, backend, crop_shift=int(fault == "crop shifted 1 px"))
        out.append({"pixels": torch.from_numpy(rgb.copy()), "geometry": torch.from_numpy(img.copy()),
                    "normalized": normalize_as(img, cfg, fault, dtype)})
    pos = model.pos
    if fault == "transposed positions":
        p, g = cfg.prefix, cfg.grid
        pos = torch.cat([pos[:p], pos[p:].reshape(g, g, -1).transpose(0, 1).reshape(g * g, -1)])
    enc = model(torch.stack([o["normalized"] for o in out]), pos)
    for i, o in enumerate(out):
        o.update({k: enc[k][i] for k in ("patch_embed", "tokens", "patches", "pooled")})
    return out
