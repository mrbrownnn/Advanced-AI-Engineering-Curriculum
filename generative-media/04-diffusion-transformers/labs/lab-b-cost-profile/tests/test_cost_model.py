"""Lesson GM4.3: the worked numbers, and the properties behind them."""
import math

import pytest

from cost_model import (attention_share, forward_flops, image_flops, max_batch, score_bytes, tokens, tokens_at_share)

D, L = 1152, 28


def test_tokens():
    assert [tokens(256), tokens(512), tokens(1024), tokens(1024, 32, 1)] == [256, 1024, 4096, 1024], \
        "HINT: resolution, VAE factor and patch size enter the same way."
    assert tokens(1024, patch=4) == tokens(512, patch=2), "HINT: doubling both side and patch keeps N."
    for bad in ((250, 8, 2), (8, 8, 2)):
        with pytest.raises(ValueError):
            tokens(*bad)
            pytest.fail("HINT: a grid that does not divide evenly is an error.")


def test_forward_flops_worked_example():
    assert forward_flops(256, D, L) == 236_760_072_192, "HINT: FLOPs, not multiply-accumulates."
    growth = forward_flops(4096, D, L) / forward_flops(1024, D, L)
    assert math.isclose(growth, 5.548, abs_tol=1e-3), f"512 to 1024 px gives {growth:.3f}x. HINT: which term is quadratic?"


def test_attention_share_is_a_share():
    assert math.isclose(attention_share(6 * D, D), 0.5), "HINT: at N = 6d both terms are equal, so the share is one half."
    for N in (256, 4096):
        attention = forward_flops(2 * N, D, 1) - 2 * forward_flops(N, D, 1)     # 2 x the quadratic term
        assert math.isclose(attention_share(N, D), attention / 2 / forward_flops(N, D, 1)), \
            "HINT: the share must agree with your forward_flops. The denominator is all block FLOPs."


def test_tokens_at_share_inverts_the_share():
    for s in (0.0, 0.1, 1 / 3, 0.5, 0.9):
        assert math.isclose(attention_share(tokens_at_share(s, D), D), s, abs_tol=1e-12), \
            "HINT: put the result back into attention_share."


def test_image_flops_scale_with_steps_and_guidance():
    assert math.isclose(image_flops(256, D, L, 250, True) / 1e12, 118.38, abs_tol=0.01), \
        "HINT: guidance evaluates two branches at every step."
    assert image_flops(256, D, L, 250, False) == image_flops(256, D, L, 125, True), "HINT: S x g is what counts."


def test_score_memory():
    assert score_bytes(4096, 1) == 32 * 2 ** 20 and score_bytes(4096, 16) == 512 * 2 ** 20, \
        "HINT: Lesson GM4.3 memory note, 16-bit values."
    assert score_bytes(8192, 16, samples=2) == 8 * score_bytes(4096, 16), "HINT: quadratic in N, linear in samples."


def test_max_batch_edges():
    assert [max_batch(100, 10, 30), max_batch(99, 10, 30), max_batch(5, 10, 30)] == [3, 2, 0], \
        "HINT: whole images only; exactly full still fits; never negative."
