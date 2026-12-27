"""BREAK: starter/bugged_pairs.py feeds a reflow run that trains without errors and is wrong.

Measure it, find the cause, and fix it in place.
"""
import torch

from bugged_pairs import PairBuffer
from flow import cfm_loss
from toy import fit, rng, sample_noise

HINT = ("HINT: here each start has one end and the paths never cross, so the best loss is almost 0. Record the "
        "loss at every step. When does it stop looking like that, and what happened in the buffer at that step?")


def test_a_deterministic_coupling_can_be_learned():
    z0 = sample_noise(1024, rng(0))
    buffer = PairBuffer(z0, 2 * z0 + 1, batch=128, seed=3)
    _, losses = fit(cfm_loss, buffer.next_batch, steps=300)
    late = sum(losses[-50:]) / 50
    assert late < 0.1, f"loss over the last 50 steps: {late:.3f}. {HINT}"


def test_epochs_still_cover_the_data_in_a_new_order():
    z0 = torch.arange(12.0).reshape(-1, 1)
    buffer = PairBuffer(z0, z0 + 100, batch=4, seed=1)
    epochs = [torch.cat([buffer.next_batch()[0] for _ in range(3)]).flatten().tolist() for _ in range(3)]
    assert all(sorted(e) == list(range(12)) for e in epochs), "HINT: the fix must still visit each pair once per epoch."
    assert epochs[1] != epochs[2] and epochs[1] != sorted(epochs[1]), "HINT: the fix must still shuffle between epochs."
