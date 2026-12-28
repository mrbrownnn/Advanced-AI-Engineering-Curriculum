"""A stage-by-stage parity harness (Lesson 1.7)."""
from __future__ import annotations

import torch

STAGES = ("pixels", "geometry", "normalized", "patch_embed", "tokens", "pooled")
FEATURES = ("exif", "alpha", "trns", "gray", "non-square", "odd size")


def ulp(x, dtype):
    mantissa = {torch.bfloat16: 7, torch.float32: 23}[dtype]
    exponent = torch.floor(torch.log2(x.abs().double().clamp_min(2.0 ** -126)))
    return 2.0 ** (exponent - mantissa)


def compare(cand, gold, dtype=None):
    if cand.shape != gold.shape:
        return {"delta_max": float("inf"), "rho": 1.0, "steps_max": float("inf")}
    if dtype is not None:
        cand, gold = cand.to(dtype), gold.to(dtype)
    d = (cand.double() - gold.double()).abs()
    steps = d if dtype is None else d / ulp(gold, dtype)
    return {"delta_max": float(d.max()), "rho": float((d > 0).double().mean()), "steps_max": float(steps.max())}


def compare_stages(cand, gold, dtype):
    return {s: compare(cand[s], gold[s], None if s in ("pixels", "geometry") else dtype) for s in STAGES}


def first_divergent_stage(diffs):
    return next((s for s in STAGES if diffs[s]["rho"] > 0), None)


def first_failure(diffs, limits):
    for s in STAGES:
        if s in limits:
            steps, rho = limits[s]
            if diffs[s]["steps_max"] > steps or diffs[s]["rho"] > rho:
                return s
    return None


def gate(reports, limits, min_cosine):
    out = []
    for name, r in reports.items():
        stage = first_failure(r["diffs"], limits)
        if stage is None and not r["cosine"] >= min_cosine:
            stage = "cosine"
        if stage is not None:
            out.append((name, stage))
    return out


def missing_features(uploads):
    have = set()
    for u in uploads:
        h, w = u.pixels.shape[:2]
        have |= {f for f, yes in (("exif", u.orientation != 1), ("alpha", u.mode == "RGBA"), ("trns", u.trns is not None),
                                  ("gray", u.mode == "L"), ("non-square", h != w), ("odd size", h % 2 or w % 2)) if yes}
    return [f for f in FEATURES if f not in have]
