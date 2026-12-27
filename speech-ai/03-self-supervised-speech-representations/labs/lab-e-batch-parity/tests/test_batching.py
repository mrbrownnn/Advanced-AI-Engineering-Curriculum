import math
import pathlib

import numpy as np
import pytest
import torch
from batching import bucket, frame_mask, make_batch, max_difference, normalize, padding_ratios, real_frames
from convstack import ConvStack
from toy_asr import load_model, make_clip

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures"


def test_normalize():
    z = normalize(torch.tensor([1.0, 3.0, 5.0, 7.0]))
    assert z[-1].item() == pytest.approx(3 / math.sqrt(5), abs=1e-4), "HINT: Lesson 3.2 toy: mean 4, variance 5."
    assert torch.isfinite(normalize(torch.full((10,), 0.3))).all(), "HINT: the 1e-7 protects a constant clip."


def test_real_frames_is_about_real_audio_only():
    assert [real_frames(n) for n in (0, 399, 400, 719, 720, 16000, 48000)] == [0, 0, 1, 1, 2, 49, 149], \
        "HINT: the closed form of LAB A, never negative."
    model = ConvStack(channels=4, seed=1)
    clip = torch.randn(2500, generator=torch.Generator().manual_seed(0))
    clean, dirty = (torch.cat([clip, torch.full((3000,), v)]) for v in (0.0, 9.0))
    same = (model(clean[None])[0] == model(dirty[None])[0]).all(-1)
    assert int(same.long().cumprod(0).sum()) == real_frames(2500), \
        "HINT: change the padding value. The frames that stay the same are the real ones."


def test_make_batch_pads_and_normalizes_on_the_clip():
    a, b = torch.tensor([1.0, 3.0, 5.0, 7.0]), torch.arange(12.0)
    batch, lengths = make_batch([a, b], True)
    assert batch.shape == (2, 12) and list(lengths) == [4, 12], "HINT: pad to the longest clip; return true lengths."
    assert batch[0, 3].item() == pytest.approx(1.342, abs=1e-3), "HINT: statistics over real samples only."
    assert (batch[0, 4:] == 0).all(), "HINT: padding is zero after normalization."


def test_make_batch_can_build_the_faulty_order():
    batch, _ = make_batch([torch.tensor([1.0, 3.0, 5.0, 7.0])], True, over="padded", pad_to=12)
    assert batch[0, 3].item() == pytest.approx(2.480, abs=1e-3), "HINT: Lesson 3.2 toy, padded case: mean 1.333."
    assert batch[0, -1].item() == pytest.approx(-1.3333 / math.sqrt(5.2222), abs=1e-3), \
        "HINT: in this order the padding is no longer zero."


def test_make_batch_without_normalization_and_with_a_short_target():
    clip = torch.tensor([1.0, 3.0])
    for over in ("clip", "padded"):
        assert make_batch([clip], False, over, pad_to=3)[0].tolist() == [[1.0, 3.0, 0.0]], "HINT: leave the samples alone."
    with pytest.raises(ValueError):
        make_batch([clip], True, pad_to=1)
    assert clip.tolist() == [1.0, 3.0], "HINT: do not change the caller's audio."


@pytest.mark.parametrize("total", [48000, 48100, 33333])
def test_frame_mask_counts(total):
    lengths = [16000, 16300, 23456, 400, total]
    mask = frame_mask(lengths, total)
    assert mask.dtype == torch.bool and mask.shape == (5, real_frames(total)), "HINT: one column per frame of the batch."
    assert mask.sum(1).tolist() == [real_frames(n) for n in lengths], "HINT: count frames from each true length."
    assert (mask.long().diff(dim=1) <= 0).all(), "HINT: real frames come first."


def test_padding_ratio():
    assert padding_ratios([16000, 48000], 48000) == pytest.approx([2 / 3, 0]), "HINT: padding over total, per row."


def test_max_difference():
    single = [torch.zeros(2, 3), torch.zeros(4, 3)]
    batched = torch.zeros(2, 4, 3)
    batched[0, 2:] = 99.0
    assert max_difference(single, batched) == 0, "HINT: frames 2 and 3 of clip 0 exist only because of padding."
    batched[1, 3, 0] = -0.5
    assert max_difference(single, batched) == pytest.approx(0.5), "HINT: absolute value, worst frame, all clips."


def test_bucket():
    lengths = [100, 30, 90, 100, 31, 50]
    batches = bucket(lengths, 0.2, 8)
    assert sorted(i for b in batches for i in b) == list(range(6)), "HINT: each clip exactly once."
    for b in batches:
        longest = max(lengths[i] for i in b)
        assert 1 - min(lengths[i] for i in b) / longest <= 0.2, f"HINT: batch {b} pads too much."
    assert len(batches) == 3, "HINT: 30 with 31, 50 alone, 90 with both 100s."
    assert sorted(map(len, bucket([7] * 5, 0.0, 2))) == [1, 2, 2], "HINT: equal lengths may share a batch, up to max_clips."


def parity(name, over="clip", mask=True):
    model, rng = load_model(name, FIXTURES), np.random.default_rng(1)
    clips = [make_clip(rng, s)[0] for s in (1.0, 1.7, 3.0)]
    batch, lengths = make_batch(clips, True, over)
    single = [model(make_batch([c], True)[0])[0][0] for c in clips]
    return max_difference(single, model(batch, frame_mask(lengths, batch.shape[1]) if mask else None)[0])


def test_layer_norm_with_a_mask_is_at_float_tolerance():
    assert parity("toy-layer") < 1e-4, "HINT: with clip statistics and a correct mask, nothing can see the padding."


def test_each_leak_is_visible():
    assert parity("toy-layer", mask=False) > 1e-2, "HINT: without a mask, attention reads padding frames."
    assert parity("toy-layer", over="padded") > 1e-2, "HINT: padded statistics rescale the real samples."
    assert parity("toy-group") > 1e-2, "HINT: group norm takes statistics over time. A mask in attention comes too late."


def test_bucket_limit_holds_for_a_slow_climb():
    lengths = [100, 110, 121, 133, 146, 160]
    for b in bucket(lengths, 0.12, 8):
        ratio = 1 - min(lengths[i] for i in b) / max(lengths[i] for i in b)
        assert ratio <= 0.12, f"HINT: each clip is close to its neighbour, but batch {b} as a whole has ratio {ratio:.2f}."
