"""BREAK: starter/bugged_batcher.py returns features of the right shape, in the right order.

Needs your batching.py. Compare with single inference, find the cause, and fix it in place.
"""
import pathlib

import numpy as np
import torch
from batching import make_batch, real_frames
from bugged_batcher import DynamicBatcher
from toy_asr import load_model, make_clip

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures"


def test_dynamic_batching_equals_single_inference():
    model, rng = load_model("toy-layer", FIXTURES), np.random.default_rng(5)
    clips = [make_clip(rng, s)[0] for s in rng.uniform(0.6, 2.5, 24)]
    out = DynamicBatcher(model, True).run(clips)
    assert [len(f) for f in out] == [real_frames(len(c)) for c in clips], "HINT: one feature row per real frame, input order."
    diff = [float((model(make_batch([c], True)[0])[0][0] - f).abs().max()) for c, f in zip(clips, out)]
    bad = [i for i, d in enumerate(diff) if d > 1e-4]
    assert not bad, (f"HINT: {len(bad)} of {len(clips)} clips differ, worst {max(diff):.3g}; the others match to float error. "
                     "What do the differing clips have in common? Look at what the model is told, not only at what it returns.")
