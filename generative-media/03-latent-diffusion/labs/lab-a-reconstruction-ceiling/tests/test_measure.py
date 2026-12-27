import math

import pytest
import torch
from torch import nn

import toy_vae
from measure import decode_tiled, diagnose, optimize_latent, overflow_layers, psnr


def test_psnr_full_and_crop():
    x = torch.zeros(1, 3, 20, 20)
    y = x.clone()
    assert psnr(x, y) == math.inf, "HINT: the contract defines identical inputs."
    y[..., 5:10, 10:15] = 0.1
    assert psnr(x, y, (5, 10, 5)) == pytest.approx(20, abs=1e-3), "HINT: an error of 0.1 everywhere is 20 dB."
    assert psnr(x, y) == pytest.approx(20 + 10 * math.log10(16), abs=1e-3), \
        "HINT: the box is 1/16 of the image. A full-image score dilutes its error."
    assert psnr(x, y, (10, 5, 5)) == math.inf, "HINT: a box is (top, left, side)."


@pytest.fixture(scope="module")
def vae():
    return toy_vae.load()


@pytest.fixture(scope="module")
def text(vae):
    x, boxes = toy_vae.images("text", 3, seed=5)
    return x, boxes, vae.encode(x)


def test_optimized_latent_improves_the_crop(vae, text):
    x, boxes, z0 = text
    keep = z0.clone()
    z = optimize_latent(vae.decode, x, z0, boxes, steps=60)
    assert torch.equal(z0, keep) and not z.requires_grad, "HINT: work on a detached copy of z0."
    for i, box in enumerate(boxes):
        gain = psnr(x[i], vae.decode(z)[i], box) - psnr(x[i], vae.decode(z0)[i], box)
        assert gain > 0.25, f"image {i} gained {gain:.2f} dB. HINT: is the loss restricted to the box?"


def test_optimizer_keeps_the_best_latent_per_image(vae, text):
    x, boxes, z0 = text
    z = optimize_latent(vae.decode, x, z0, boxes, steps=4, lr=30.0)
    for i, box in enumerate(boxes):
        assert psnr(x[i], vae.decode(z)[i], box) >= psnr(x[i], vae.decode(z0)[i], box) - 1e-3, \
            "HINT: a huge step makes things worse. Remember the best latent, starting with z0."


def test_images_do_not_affect_each_other(vae, text):
    x, boxes, z0 = text
    together = optimize_latent(vae.decode, x, z0, boxes, steps=15)
    alone = optimize_latent(vae.decode, x[:1], z0[:1], boxes[:1], steps=15)
    assert torch.allclose(together[:1], alone, atol=2e-2), "HINT: choose the best step for each image, not for the batch."


def test_diagnose():
    assert diagnose(31, 40, 30) == "ok", "HINT: a good round trip needs no further search."
    assert diagnose(22, 33, 30) == "encoder loss", "HINT: some latent reaches the detail."
    assert diagnose(22, 25, 30) == "decoder range suspected", "HINT: the search failed as well."


UPSAMPLE = nn.Upsample(scale_factor=8, mode="nearest")


@pytest.mark.parametrize("tile,overlap", [(4, 0), (4, 1), (5, 2), (6, 5), (16, 3)])
def test_tiling_is_exact_when_the_decoder_has_no_context(tile, overlap):
    z = torch.randn(2, 4, 13, 9, generator=torch.Generator().manual_seed(1))
    seen = []

    def decode(part):
        seen.append(part.shape)
        return UPSAMPLE(part)

    out = decode_tiled(decode, z, tile, overlap, 8)
    assert out.shape == (2, 4, 104, 72) and torch.allclose(out, UPSAMPLE(z), atol=1e-5), \
        "HINT: are the weights normalized, and does the last tile end at the border?"
    assert max(max(s[-2:]) for s in seen) <= tile, "HINT: a larger tile defeats the purpose, which is memory."


def test_overlap_reduces_the_seam(vae):
    z = vae.encode(toy_vae.images("photo", 2, seed=8, scale=2)[0])
    full = vae.decode(z)
    err = [float(((decode_tiled(vae.decode, z, 6, o, 8) - full) ** 2).mean()) for o in (0, 3)]
    assert 0 < err[1] < err[0] / 2, f"squared errors {err}. HINT: do the weights fall towards the tile edges?"


@pytest.mark.parametrize("overlap", [-1, 4])
def test_bad_overlap(overlap):
    with pytest.raises(ValueError):
        decode_tiled(UPSAMPLE, torch.zeros(1, 4, 8, 8), 4, overlap, 8)
        pytest.fail("HINT: the stride tile - overlap must be positive and leave no gaps.")


def test_overflow_layers():
    peaks = [("a", 10.0), ("b", 65504.0), ("c", 70000.0), ("d", math.inf), ("e", math.nan)]
    assert overflow_layers(peaks) == ["c", "d", "e"], "HINT: 65504 is the largest finite fp16 value."
