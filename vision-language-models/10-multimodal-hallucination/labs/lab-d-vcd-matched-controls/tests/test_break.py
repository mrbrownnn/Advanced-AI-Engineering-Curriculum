"""BREAK: starter/bugged_vcd.py decodes and its captions look fine. One thing in it is wrong.

These tests do not need your contrast.py. They check the loop alone.
"""
import torch

import toy_vlm as M
import toy_world as W
from bugged_vcd import vcd_generate

HINT = ("HINT: each branch must behave as if the other one did not exist. Log the largest difference between the two "
        "branches at every step, and compare the noisy branch with a separate run on the distorted images.")
scenes = W.make_scenes(8, seed=5)
IM = torch.tensor(W.images(scenes))
BAD = torch.tensor(W.images(W.make_scenes(8, seed=6)))
DETAIL = [W.prompt_ids("detail")] * 8
model = M.load("base")


def alone(images, texts, step):
    """Logits after `step` tokens of the given texts, from one uncached forward pass."""
    ids = torch.tensor([W.prompt_ids("detail") + W.encode(t.replace(".", " .").replace(",", " ,"))[:step] for t in texts])
    with torch.no_grad():
        return model(ids, images=images)[:, -1]


def test_clean_branch_decodes_like_the_model():
    got = vcd_generate(model, DETAIL, IM, BAD, lambda clean, noisy: clean)
    assert got == M.generate(model, DETAIL, IM), "HINT: without contrast the loop is ordinary greedy decoding."


def test_first_step_uses_both_images():
    trace = []
    vcd_generate(model, DETAIL, IM, BAD, lambda clean, noisy: clean, max_new=1, trace=trace)
    assert torch.allclose(trace[0][0], alone(IM, [""] * 8, 0), atol=1e-3), HINT
    assert torch.allclose(trace[0][1], alone(BAD, [""] * 8, 0), atol=1e-3), HINT


def test_later_steps_use_both_images():
    trace = []
    texts = vcd_generate(model, DETAIL, IM, BAD, lambda clean, noisy: clean, max_new=12, trace=trace)
    for step in (1, 2, 5, 11):
        assert torch.allclose(trace[step][0], alone(IM, texts, step), atol=1e-3), HINT
        assert torch.allclose(trace[step][1], alone(BAD, texts, step), atol=1e-3), f"step {step}. " + HINT


def test_following_the_noisy_branch_describes_the_other_image():
    got = vcd_generate(model, DETAIL, IM, BAD, lambda clean, noisy: noisy)
    assert got == M.generate(model, DETAIL, BAD), HINT
