"""A stage-by-stage parity harness (Lesson 1.7). You write the bodies.

A pipeline run is a dict: one tensor per stage in STAGES. "pixels" and "geometry" are uint8 images. The other
stages are floating point. "Steps" are units in the last place: the distance from a value to the next one.
"""
from __future__ import annotations

import torch  # noqa: F401

STAGES = ("pixels", "geometry", "normalized", "patch_embed", "tokens", "pooled")
FEATURES = ("exif", "alpha", "trns", "gray", "non-square", "odd size")


def ulp(x, dtype):
    """The step of `dtype` (torch.bfloat16 or torch.float32) at each value of x, as float64.

    BF16 stores 7 mantissa bits, FP32 stores 23. Below 2**-126 use the step at 2**-126, so 0 is safe.
    """
    raise NotImplementedError("HINT: between 1 and 2 a BF16 step is 1/128. Between 2 and 4 it is twice that.")


def compare(cand, gold, dtype=None):
    """{"delta_max", "rho", "steps_max"} as floats.

    dtype given: cast BOTH tensors to it first; steps are measured at the gold value.
    dtype None: no cast; one step is 1 (8-bit levels). Subtract in a type that cannot wrap or round.
    Different shapes: delta_max and steps_max are inf, rho is 1.
    """
    raise NotImplementedError("HINT: cast first, then subtract in float64. The order of these two matters.")


def compare_stages(cand, gold, dtype):
    """{stage: compare(...)} for every stage. The two uint8 stages are compared in levels."""
    raise NotImplementedError("HINT: dtype=None for the image stages.")


def first_divergent_stage(diffs):
    """The first stage, in pipeline order, with any difference at all. None if there is none."""
    raise NotImplementedError("HINT: every later stage differs too. Only the first one names the fault.")


def first_failure(diffs, limits):
    """The first stage outside its limits, or None. limits: {stage: (max steps, max rho)}.

    Stages without a limit are not judged. A value equal to its limit passes.
    """
    raise NotImplementedError("HINT: a stage must respect BOTH limits.")


def gate(reports, limits, min_cosine):
    """List of (image name, reason) for every image that fails. An empty list means the candidate passes.

    reports: {image name: {"diffs": ..., "cosine": float}}. The reason is the first failing stage, or "cosine" when
    all stages pass but the cosine is below min_cosine. A cosine that is not a number fails.
    """
    raise NotImplementedError("HINT: judge each image. A mean over images hides the one rotated photo.")


def missing_features(uploads):
    """The entries of FEATURES, in order, that no upload has.

    exif: orientation is not 1. alpha: mode "RGBA". trns: a tRNS colour. gray: mode "L".
    non-square and odd size (either side odd): from the stored pixels.
    """
    raise NotImplementedError("HINT: a test set cannot fail on a case that it does not contain.")
