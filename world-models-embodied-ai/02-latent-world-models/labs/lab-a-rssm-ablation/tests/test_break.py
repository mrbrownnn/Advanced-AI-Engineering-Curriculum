"""BREAK: starter/bugged_openloop.py runs and gives a smooth, believable curve. It is wrong.

Needs your RSSM methods. Measure it, find the cause, and fix it in place.
"""
import torch

from bugged_openloop import predict, rolling_error
from rssm import RSSM, Config
from world import sample_batch

HINT = "HINT: write down everything a prediction for step start + k may depend on. Then change one input at a time."


def setup():
    torch.manual_seed(0)
    return RSSM(Config()), sample_batch(16, 30, torch.Generator().manual_seed(0))


def test_predictions_depend_only_on_what_was_known():
    m, b = setup()
    run = lambda: predict(m, b, 8, 12, torch.Generator().manual_seed(1))
    before = run()
    b.obs[:, 8:] = b.obs[:, 8:].flip(0)
    assert torch.allclose(run(), before), "The forecast from step 8 changed. " + HINT
    b.obs[:, 7] = b.obs[:, 7].flip(0)
    assert not torch.allclose(run(), before), "HINT: the frames before the start must still be used."


def test_forecast_uses_its_own_actions():
    m, b = setup()
    run = lambda: predict(m, b, 8, 12, torch.Generator().manual_seed(1))
    before = run()
    b.actions[:, 12, 0] += 1
    after = run()
    assert torch.allclose(after[:, :4], before[:, :4]) and not torch.allclose(after[:, 4], before[:, 4]), HINT


def test_rolling_error_shape():
    m, b = setup()
    assert len(rolling_error(m, b, 10, torch.Generator().manual_seed(1))) == 10
