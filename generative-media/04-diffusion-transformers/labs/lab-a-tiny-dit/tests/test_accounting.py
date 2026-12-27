"""Lessons GM4.2 and GM4.3: counts by hand against counts from the code."""
from dataclasses import replace

import pytest
import torch

from accounting import (block_params, example_inputs, full_flops, model_params, profile_flops, relative_error,
                        simple_flops)
from dit import XL2, Config, TinyDiT

GRID = [Config(), Config(width=64, depth=3), Config(patch=4, learn_sigma=False), Config(latent=16, channels=3, classes=7),
        Config(latent=8, patch=8, width=48, depth=1)]


def test_dit_xl2_worked_numbers():
    assert block_params(1152) == 23_905_152, "HINT: do not forget the biases and the adaLN layer."
    assert model_params(XL2) == 674_834_720, "HINT: compare each term with the list in Lesson GM4.2."
    assert model_params(XL2, include_frozen=True) == 675_129_632, "HINT: the position embedding has N x d values."
    assert simple_flops(XL2) == 236_760_072_192, "HINT: use the FLOP convention, not multiply-accumulates."


@pytest.mark.parametrize("cfg", GRID, ids=str)
def test_parameter_formula_matches_the_model(cfg):
    m = TinyDiT(cfg)
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert model_params(cfg) == trainable, f"model has {trainable}. HINT: which layer depends on what changed here?"
    assert model_params(cfg, True) == sum(p.numel() for p in m.parameters()), "HINT: frozen values count here."


@pytest.mark.parametrize("cfg", GRID, ids=str)
def test_full_flops_match_the_profiler(cfg):
    measured = profile_flops(TinyDiT(cfg), *example_inputs(cfg))
    assert full_flops(cfg) == measured, \
        f"profiler {measured}, yours {full_flops(cfg)}. HINT: which layers sit outside the attention and the MLP? " \
        "Does the missing amount grow with N or not?"
    assert simple_flops(cfg) < measured, "HINT: simple_flops is the lesson formula. Keep the extra terms out of it."


def test_xl2_flops_match_without_allocating_weights():
    for cfg in (XL2, replace(XL2, latent=64), replace(XL2, patch=4)):
        with torch.device("meta"):
            m = TinyDiT(cfg)
        assert full_flops(cfg) == profile_flops(m, *example_inputs(cfg, "meta")), \
            "HINT: the count must hold for the real configuration as well."


def test_relative_error_keeps_sign_and_base():
    assert relative_error(50, 100) == -0.5 and relative_error(200, 100) == 1.0, \
        "HINT: a prediction in multiply-accumulates should show up as -50% against a FLOP profiler."
