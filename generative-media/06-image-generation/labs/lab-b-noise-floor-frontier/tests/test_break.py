"""BREAK: starter/bugged_fid.py runs, passes a smoke test, and is wrong. Measure it, then fix it in place."""
import numpy as np
import pytest

from bugged_fid import FidService, RunningStats
from quality import fid

HINT = ("HINT: FID is a function of two sets of images. List what else your numbers depend on, and vary "
        "one thing at a time: the images, how they are grouped into batches, and their order.")


def sample(seed, scale=1.0, n=600):
    """Features of three prompts with different means, stored prompt by prompt."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0, 0], [4, 0, 1, 0], [0, 3, 0, 2]]) * scale
    return np.concatenate([c + rng.normal(size=(n // 3, 4)) for c in centers])


def run(real, generated, batch):
    service = FidService(4)
    for side, x in (("real", real), ("generated", generated)):
        for i in range(0, len(x), batch):
            service.update(side, x[i:i + batch])
    return service.compute()


def test_smoke_shuffled_batches():
    rng = np.random.default_rng(9)
    real, gen = (rng.permutation(sample(s, k)) for s, k in ((1, 1.0), (2, 0.6)))
    assert run(real, gen, 200) == pytest.approx(fid(real, gen), rel=0.1), HINT


@pytest.mark.parametrize("batch", [600, 200, 50, 7])
def test_service_equals_the_definition(batch):
    real, gen = sample(1), sample(2, 0.6)
    want, got = fid(real, gen), run(real, gen, batch)
    assert got == pytest.approx(want, rel=1e-6), f"batch size {batch}: service {got:.4f}, definition {want:.4f}. {HINT}"


def test_service_keeps_no_images():
    stats = RunningStats(4)
    stats.update(sample(1))
    size = sum(np.size(v) for v in vars(stats).values())
    assert size < 100, "HINT: the repair must keep fixed-size sums only."
