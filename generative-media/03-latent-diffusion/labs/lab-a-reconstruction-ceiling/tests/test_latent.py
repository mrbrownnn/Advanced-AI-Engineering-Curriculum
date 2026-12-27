import pytest
import torch
from hypothesis import given, strategies as st

from latent import attention_bytes, element_ratio, fit_scale_factor, latent_shape, to_decoder, to_denoiser


def test_worked_example_shapes():
    assert latent_shape(512, 512, 8, 4) == (64, 64, 4), "HINT: divide each side by f."
    assert latent_shape(768, 512, 8, 4) == (96, 64, 4), "HINT: height comes first."
    assert element_ratio(8, 4) == 48, "HINT: 64 is the ratio of positions, not of elements."


@pytest.mark.parametrize("size", [(510, 512), (512, 510)])
def test_sizes_that_do_not_divide_are_refused(size):
    with pytest.raises(ValueError):
        latent_shape(*size, 8, 4)
        pytest.fail("HINT: rounding here hides a crop or a pad later in the pipeline.")


@given(st.integers(1, 40), st.integers(1, 40), st.sampled_from([1, 2, 4, 8, 16, 32]), st.integers(1, 32))
def test_ratio_agrees_with_the_shapes(a, b, f, c):
    h, w, ch = latent_shape(a * f, b * f, f, c)
    assert element_ratio(f, c) == pytest.approx(3 * a * f * b * f / (h * w * ch)), "HINT: count both sides."


def test_attention_memory_worked_example():
    assert attention_bytes(4096, 2, 8, 2) == 536_870_912, "HINT: Lesson GM3.2, M = E * s."
    assert attention_bytes(4 * 4096, 2, 8, 2) == 16 * attention_bytes(4096, 2, 8, 2), \
        "HINT: twice the image side is four times the tokens."


def test_scale_factor_direction():
    g = torch.Generator().manual_seed(0)
    raw = 3 + 5.49 * torch.randn(4, 4, 16, 16, generator=g)
    s = fit_scale_factor(raw)
    assert isinstance(s, float) and s == pytest.approx(0.182, abs=0.01), "HINT: the inverse, and not of the variance."
    assert float(to_denoiser(raw, s).std()) == pytest.approx(1, abs=1e-4), "HINT: the denoiser wants unit variance."
    assert torch.allclose(to_decoder(to_denoiser(raw, s), s), raw, atol=1e-4), "HINT: the two must cancel."
