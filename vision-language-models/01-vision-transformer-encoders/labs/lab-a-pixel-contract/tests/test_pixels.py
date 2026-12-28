import pathlib

import numpy as np
import pytest

from geometry_ops import CLIP_MEAN, CLIP_STD, HALF
from pixels import (allowed_range, channel_stats, exif_transpose, flatten_alpha, load_rgb, normalize, preprocess,
                    tensor_diff)
from scenes import Upload, upload_set
from tiny_vit import CONFIGS

GOLDEN = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "golden.npz"
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def flat(v, n=2):
    return np.full((n, n, 3), v, np.uint8)


@pytest.mark.parametrize("tag,row0,col0", [(1, "top", "left"), (2, "top", "right"), (3, "bottom", "right"),
                                           (4, "bottom", "left"), (5, "left", "top"), (6, "right", "top"),
                                           (7, "right", "bottom"), (8, "left", "bottom")])
def test_every_orientation_tag(tag, row0, col0):
    stored = np.arange(12, dtype=np.uint8).reshape(3, 4, 1)
    up = np.asarray(exif_transpose(stored, tag))
    side = {"top": up[0], "bottom": up[-1], "left": up[:, 0], "right": up[:, -1]}
    assert sorted(side[row0].ravel()) == [0, 1, 2, 3], f"HINT: tag {tag}: stored row 0 is the visual {row0} side."
    assert sorted(side[col0].ravel()) == [0, 4, 8], f"HINT: tag {tag}: stored column 0 is the visual {col0} side."


def test_unknown_tag_changes_nothing():
    p = np.arange(12, dtype=np.uint8).reshape(3, 4, 1)
    assert np.array_equal(exif_transpose(p, 0), p), "HINT: tag 0 appears in real files. Leave the pixels alone."


def test_alpha_is_blended_over_the_background():
    p = np.array([[[200, 100, 0, 0], [200, 100, 0, 255], [200, 100, 0, 51]]], np.uint8)
    got = flatten_alpha(p, background=(255, 255, 255))
    assert got.dtype == np.uint8 and got.tolist() == [[[255, 255, 255], [200, 100, 0], [244, 224, 204]]], \
        "HINT: alpha 51 is 20% image and 80% background. uint8 products overflow."
    assert flatten_alpha(p, background=(0, 0, 0))[0, 2].tolist() == [40, 20, 0], "HINT: use the background argument."


def test_trns_is_transparency_without_an_alpha_channel():
    p = np.array([[[0, 0, 0], [0, 0, 9], [7, 7, 7]]], np.uint8)
    assert flatten_alpha(p, trns=(0, 0, 0)).tolist() == [[[255] * 3, [0, 0, 9], [7, 7, 7]]], \
        "HINT: a pixel is transparent only if ALL its channels match the tRNS colour."
    assert np.array_equal(flatten_alpha(p), p), "HINT: without tRNS, black is just black."
    gray = np.array([[[0], [80]]], np.uint8)
    assert flatten_alpha(gray, trns=(0,)).tolist() == [[[255] * 3, [80] * 3]], "HINT: gray files can carry tRNS too."


def test_load_rgb_reads_both_kinds_of_metadata():
    p = np.zeros((2, 3, 3), np.uint8)
    p[0] = 90
    got = load_rgb(Upload("x", "x", p, "RGB", orientation=6, trns=(0, 0, 0)))
    assert got.shape == (3, 2, 3), "HINT: tag 6 swaps height and width."
    assert (got[:, 1] == 90).all() and (got[:, 0] == 255).all(), "HINT: stored row 0 is the right side under tag 6."


def test_lesson_normalization_values():
    assert normalize(flat(128), CLIP_MEAN, CLIP_STD)[0, 0, 0] == pytest.approx(0.0763, abs=5e-5), "HINT: v = 128, CLIP red."
    assert normalize(flat(200), CLIP_MEAN, CLIP_STD)[0, 0, 0] == pytest.approx(1.127, abs=5e-4), "HINT: v = 200, CLIP red."
    assert normalize(flat(128), HALF, HALF)[0, 0, 0] == pytest.approx(0.0039, abs=5e-5), "HINT: SigLIP constants."
    assert normalize(flat(128), *IMAGENET)[0, 0, 0] == pytest.approx(0.0741, abs=5e-5), "HINT: ImageNet constants."


def test_normalize_layout_and_dtype():
    img = np.zeros((2, 5, 3), np.uint8)
    img[1, 4] = (255, 0, 0)
    x = normalize(img, HALF, HALF)
    assert x.shape == (3, 2, 5) and x.dtype == np.float32, "HINT: channels first, float32."
    assert x[0, 1, 4] == 1 and x[2, 1, 4] == -1, "HINT: move the channel axis. Do not reshape."


def test_allowed_range():
    lo, hi = allowed_range(CLIP_MEAN, CLIP_STD)
    assert lo[0] == pytest.approx(-1.792, abs=5e-4) and hi[0] == pytest.approx(1.930, abs=5e-4), "HINT: pixels 0 and 255."
    lo, hi = allowed_range(HALF, HALF)
    assert np.allclose(lo, -1) and np.allclose(hi, 1), "HINT: SigLIP maps to exactly [-1, 1]."


def test_stats_and_diff():
    x = np.stack([np.zeros((2, 4)), np.full((2, 4), 3.0), np.tile([0.0, 2.0], (2, 2))])
    mean, std = channel_stats(x)
    assert np.allclose(mean, [0, 3, 1]) and np.allclose(std, [0, 0, 1]), "HINT: one number per channel."
    y = x.copy()
    y[0, 0, 0] = -5
    assert tensor_diff(y, x) == (5.0, 1 / 24), "HINT: absolute difference, and one of 24 elements."
    assert tensor_diff(x, x) == (0.0, 0.0), "HINT: identical tensors."


@pytest.mark.parametrize("name", ["toy-clip", "toy-siglip"])
def test_pipeline_matches_the_golden_tensors(name):
    cfg, tolerance = CONFIGS[name], 1e-5
    with np.load(GOLDEN) as gold:
        for u in upload_set(seed=7, per_kind=1):
            want = (gold[f"{name}/{u.name}"] / 255 - np.array(cfg.mean)) / np.array(cfg.std)
            got = preprocess(u, cfg)
            assert got.shape == (3, 56, 56), "HINT: channels first, at the encoder's size."
            worst = np.abs(got - want.transpose(2, 0, 1)).max()
            assert worst < tolerance, f"HINT: {u.name} ({u.kind}) is off by {worst:.3g}. Which step is special for this kind?"


def test_rho_counts_rounding_differences_too():
    x = np.ones((3, 4, 4), np.float32)
    y = x.copy()
    y[1, 2, 3] = np.nextafter(np.float32(1), np.float32(2))
    delta, rho = tensor_diff(y, x)
    assert 0 < delta < 1e-6 and rho == 1 / 48, "HINT: rho counts every element that is not equal. It has no tolerance."
