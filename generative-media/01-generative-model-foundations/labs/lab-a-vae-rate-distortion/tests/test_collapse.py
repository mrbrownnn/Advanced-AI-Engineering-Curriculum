"""The instruments that tell a used latent code from an ignored one."""
import pytest
import torch

from networks import AutoregressiveDecoder
from trainer import evaluate, train
from vae import active_units, resample_effect


def test_active_units_average_over_images_first():
    kl = torch.tensor([[0.0, 0.03, 0.015], [0.0, 0.001, 0.001]])
    assert active_units(kl) == 1, "HINT: a dimension is judged by its mean over the data set, not by one image."
    assert active_units(torch.full((3, 2), 0.02)) == 2, "HINT: count dimensions, not images."


def test_resample_effect_is_zero_when_the_code_is_ignored():
    x, z = torch.ones(4, 3), torch.randn(4, 3, generator=torch.Generator().manual_seed(0))
    assert resample_effect(lambda z, x: 0 * z + 1.0, x, z, -z) == (0.0, 0.0), \
        "HINT: this decoder never looks at z."


def test_resample_effect_sign_and_units():
    x = torch.tensor([[1.0, 0.0]])
    good, bad = torch.tensor([[2.0, -2.0]]), torch.tensor([[-2.0, 2.0]])
    change, cost = resample_effect(lambda z, x: z, x, good, bad)
    assert change == pytest.approx(0.7616, abs=1e-3), "HINT: compare probabilities, not logits."
    assert cost == pytest.approx(4.0, abs=1e-4), \
        "HINT: NLL with the wrong code minus NLL with the right code, summed over pixels."


def test_autoregressive_decoder_sees_only_earlier_pixels():
    torch.manual_seed(0)
    decoder, z, x = AutoregressiveDecoder(4), torch.randn(1, 4), torch.zeros(1, 64)
    flipped = x.clone()
    flipped[0, 20] = 1.0
    changed = (decoder(z, x) != decoder(z, flipped))[0]
    assert not changed[:21].any() and changed[21:].any(), \
        "HINT: provided code. If pixel 20 changes its own logit, the NLL is not a likelihood."


def test_short_training_moves_along_the_trade_off():
    low, high = (evaluate(*train(beta=b, latent=4, steps=400)[:2], n=512) for b in (0.25, 4.0))
    assert low["rate"] > high["rate"] + 1 and low["nll"] < high["nll"], \
        "HINT: a larger weight on the KL must buy a smaller rate with a worse reconstruction."
