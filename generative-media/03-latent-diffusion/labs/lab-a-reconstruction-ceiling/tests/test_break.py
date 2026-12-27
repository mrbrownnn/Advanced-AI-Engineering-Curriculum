"""BREAK: starter/bugged_codec.py. Needs your latent.py. Measure it, then fix it in place."""
import torch

import toy_vae
from bugged_codec import LatentCodec

HINT = ("HINT: a server does not handle one image at a time. Record every number of the autoencoder "
        "contract at each call, and compare the calls.")


def test_codec_with_two_requests_in_flight():
    vae = toy_vae.load()
    codec = LatentCodec(vae)
    a = toy_vae.images("texture", 1, seed=21)[0]
    b = toy_vae.images("photo", 1, seed=22)[0] * 0.3
    za = codec.encode(a)
    codec.encode(b)
    assert torch.allclose(codec.decode(za), vae.decode(vae.encode(a)), atol=1e-3), HINT
    assert torch.allclose(codec.encode(a), za, atol=1e-5), HINT


def test_first_batch_still_sets_unit_variance():
    codec = LatentCodec(toy_vae.load())
    z = codec.encode(torch.cat([toy_vae.images(k, 4, seed=23)[0] for k in toy_vae.KINDS]))
    assert abs(float(z.std()) - 1) < 1e-3, "HINT: the codec must still take its constant from data."
