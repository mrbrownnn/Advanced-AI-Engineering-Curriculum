"""Stages, the first divergent stage, batching, and MFCC."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.fft import dct

from parity import STAGES, Contract, extract_batch, first_divergent, mfcc, run_stages, stage_diffs
from signals import noise, utterance

REF = Contract()


def clip(n=8000, seed=2):
    return utterance(seed, 3)[0][:n]


def test_stage_shapes_and_order():
    s = run_stages(clip(), REF)
    assert tuple(s) == STAGES, "HINT: return every stage, in order."
    assert {k: v.shape for k, v in s.items()} == {"padded": (8400,), "window": (400,), "power": (201, 50),
                                                  "filters": (80, 201), "mel": (80, 50), "log": (80, 50),
                                                  "output": (80, 50)}, "HINT: where is the last frame dropped?"
    assert s["log"].min() >= -10 and s["output"].min() >= (s["log"].max() - 4) / 4 - 1e-12


def test_agrees_with_an_independent_implementation():
    import torch_frontend
    x = clip()
    mine = run_stages(x, REF)
    d = stage_diffs(mine, torch_frontend.stages(x, mine["filters"]))
    # The second implementation uses float32. An output difference of 1e-5 is 4e-5 in log units.
    assert first_divergent(d, 4e-5) is None and d["output"] < 1e-5, f"{d}. HINT: fix the earliest stage first."


def test_trimmed_frame_does_not_set_the_peak():
    x = np.concatenate([noise(8000, 1e-3), np.zeros(400)])
    x[-40:] = 5.0
    trimmed, kept = run_stages(x, REF), run_stages(x, replace(REF, trim_last=False))
    assert kept["power"].shape[1] == trimmed["power"].shape[1] + 1
    want = (np.maximum(trimmed["log"], trimmed["log"].max() - 8) + 4) / 4
    assert trimmed["output"] == pytest.approx(want), \
        "HINT: a frame that the model never sees must not move the floor."
    assert trimmed["log"].max() < kept["log"].max()


@pytest.mark.parametrize("change,stage", [
    ({"pad_mode": "zeros"}, "padded"), ({"window": "hann_symmetric"}, "window"), ({"hop": 200}, "power"),
    ({"trim_last": False}, "power"), ({"mel_scale": "htk"}, "filters"), ({"norm": None}, "filters"),
    ({"n_mels": 128}, "filters"), ({"log_base": "ln"}, "log"), ({"affine": False}, "output")])
def test_each_field_is_found_at_its_stage(change, stage):
    x = clip()
    d = stage_diffs(run_stages(x, replace(REF, **change)), run_stages(x, REF))
    assert first_divergent(d, 1e-5) == stage, f"{change}: {d}. HINT: which stage uses this field first?"


def test_relative_floor_needs_a_clip_that_reaches_it():
    quiet_room, noisy = utterance(3, 3, noise_amp=1e-6)[0], utterance(3, 3, noise_amp=0.02)[0]
    found = [first_divergent(stage_diffs(run_stages(x, replace(REF, relative_floor=False)), run_stages(x, REF)), 1e-5)
             for x in (quiet_room, noisy)]
    assert found == ["output", None], "HINT: a parity clip that never reaches the floor cannot test the floor."


def test_stage_diff_rules():
    base = {s: np.array([[2.0, 4.0]]) for s in STAGES}
    other = {s: np.array([[2.0, 5.0]]) for s in STAGES}
    d = stage_diffs(other, base)
    assert (d["power"], d["log"], d["output"]) == (0.25, 1.0, 1.0), "HINT: relative before the log, absolute after it."
    wide = dict(other, mel=np.array([[2.0], [4.0]]))
    assert stage_diffs(wide, base)["mel"] == float("inf"), "HINT: arrays of different shape can still be subtracted."
    zero = {s: np.zeros((1, 2)) for s in STAGES}
    assert set(stage_diffs(zero, zero).values()) == {0.0}
    assert first_divergent(dict.fromkeys(STAGES, 0.0) | {"mel": 0.1, "output": 9.0}, 1e-5) == "mel"
    assert first_divergent(dict.fromkeys(STAGES, 0.0) | {"power": float("nan")}, 1e-5) == "power", \
        "HINT: a comparison with NaN is always False."


def test_batched_peak():
    quiet, loud = 0.01 * clip(4000), 100 * clip(8000, 5)
    own, shared = (extract_batch([quiet, loud], REF, p) for p in ("sample", "batch"))
    assert own.shape == (2, 80, 50), "HINT: pad the short clip with zeros at the end."
    alone = run_stages(np.pad(quiet, (0, 4000)), REF)["output"]
    assert np.array_equal(own[0], alone), "HINT: a neighbour in the batch may not change a clip."
    assert np.array_equal(own[1], shared[1]) and np.abs(own[0] - shared[0]).max() > 0.1, \
        "HINT: which clip owns the largest peak?"


def test_mfcc_published_numbers():
    c = mfcc(np.array([[1.0], [2], [3], [4]]), 4)[:, 0]
    assert c == pytest.approx([5.0, -2.2304, 0, -0.1585], abs=1e-4), "HINT: is beta different for k = 0?"
    assert mfcc(np.full((4, 1), 2.0), 4)[:, 0] == pytest.approx([4, 0, 0, 0], abs=1e-12)
    ratio = mfcc(np.array([[1.0], [2], [4], [9]]), 3, 22) / mfcc(np.array([[1.0], [2], [4], [9]]), 3)
    assert ratio[:, 0] == pytest.approx([2.565, 4.099, 5.570], abs=1e-3), "HINT: the lifter index starts at 1."


def test_mfcc_against_scipy_and_gain():
    x = np.random.default_rng(0).normal(size=(80, 7))
    assert mfcc(x, 20) == pytest.approx(dct(x, axis=0, type=2, norm="ortho")[:20])
    shift = mfcc(x + 1.5, 20) - mfcc(x, 20)
    assert shift[0] == pytest.approx(np.full(7, 1.5 * np.sqrt(80))) and np.abs(shift[1:]).max() < 1e-9
