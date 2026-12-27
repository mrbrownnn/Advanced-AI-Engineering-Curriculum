import numpy as np
import pytest

from metrics import diversity, saturation, value_at_alignment


def flat(*rgb):
    return np.broadcast_to(np.array(rgb, float), (1, 4, 4, 3)).copy()


@pytest.mark.parametrize("rgb,want", [((0, 0, 0), 0), ((0.7, 0.7, 0.7), 0), ((1, 0, 0), 1), ((0.2, 0, 0.1), 1), ((0.8, 0.4, 0.6), 0.5)])
def test_saturation_of_flat_images(rgb, want):
    got = saturation(flat(*rgb))
    assert got.shape == (1,) and got[0] == pytest.approx(want), "HINT: (max - min) / max. Dark red is as saturated as bright red."


def test_saturation_is_per_pixel():
    x = np.zeros((1, 4, 4, 3))
    x[:, ::2, :, 0] = x[:, 1::2, :, 2] = 1                 # red and blue rows; their mean is purple
    assert saturation(x)[0] == pytest.approx(1), "HINT: average S over the pixels, not the colors."


def test_diversity():
    a, b, c = flat(0.1, 0.1, 0.1), flat(0.3, 0.3, 0.3), flat(0.6, 0.6, 0.6)
    assert diversity(np.concatenate([a, a])) == 0, "HINT: identical images."
    assert diversity(np.concatenate([a, b])) == pytest.approx(0.2), "HINT: root of the mean square, one pair only."
    assert diversity(np.concatenate([a, b, c])) == pytest.approx((0.2 + 0.5 + 0.3) / 3), "HINT: all different pairs, equal weight."


def test_value_at_alignment():
    align, value = [0.5, 0.7, 0.9, 0.8, 0.95], [1.0, 2.0, 4.0, 8.0, 16.0]
    assert value_at_alignment(align, value, 0.75) == pytest.approx(2.5), "HINT: linear between neighbours."
    assert value_at_alignment(align, value, 0.9) == pytest.approx(4), "HINT: the first point that reaches the target."
    assert value_at_alignment(align, value, 0.4) == 1.0, "HINT: already reached at the lowest scale."
    assert value_at_alignment(align, value, 0.99) is None, "HINT: do not extrapolate."
    assert value_at_alignment([0.6, 0.55, 0.8], [1, 2, 3], 0.7) == pytest.approx(2.6), "HINT: use the segment that crosses the target."
