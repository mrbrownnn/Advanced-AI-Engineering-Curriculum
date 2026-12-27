"""BREAK: starter/bugged_init.py gives a model that passes the checks at step 0 and trains badly.

Needs your dit.py. Measure it, find the cause, and fix it in place.
"""
import torch

from bugged_init import prepare
from dit import TinyDiT
from toy_task import TASK, held_out_loss, train

HINT = ("HINT: the loss does fall, so something learns. Find out which parameters receive a gradient, "
        "at step 0 and again after a few steps.")


def prepared(seed=0):
    torch.manual_seed(seed)
    m = TinyDiT(TASK)
    prepare(m, seed)
    return m


def test_prepared_model_still_starts_as_the_identity():
    m, h, c = prepared(), torch.randn(2, 16, 32), torch.randn(2, 32)
    assert all(torch.equal(b(h, c), h) for b in m.blocks), "HINT: the fix must keep the adaLN-Zero start."


def test_prepared_model_learns_to_use_other_patches():
    m = prepared()
    train(m, steps=300)
    loss = held_out_loss(m)
    assert loss < 0.12, f"held-out loss {loss:.3f} after 300 steps; a healthy start gets well below 0.12. {HINT}"
