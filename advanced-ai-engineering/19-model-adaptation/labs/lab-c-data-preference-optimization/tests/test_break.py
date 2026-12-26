"""BREAK: starter/bugged_collator.py trains without complaint. Something about it is wrong.

Measure it, find the cause, and fix it in place.
"""
import torch

import toylm
from bugged_collator import IGNORE, collate, collated_loss

HINT = "HINT: train with it, then compare whole outputs with the references, not only the loss. Which token never gets a gradient?"
EXAMPLES = [([1, 3, 30 + i, 4], [30 + i] * (1 + i % 3) + [toylm.EOS]) for i in range(24)]


def test_a_model_trained_with_it_reproduces_the_training_responses():
    torch.manual_seed(0)
    model = toylm.TinyLM(d=32, ffn=64, layers=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(80):
        loss = collated_loss(model, collate(EXAMPLES))
        opt.zero_grad()
        loss.backward()
        opt.step()
    outputs = toylm.generate(model, [p for p, _ in EXAMPLES], 6)
    right = sum(o == r for o, (_, r) in zip(outputs, EXAMPLES))
    assert right == len(EXAMPLES), f"loss {loss.item():.4f}, but {right}/{len(EXAMPLES)} outputs are right. {HINT}"


def test_no_loss_on_the_prompt_or_on_padding():
    batch = collate([([1, 3, 9, 4], [7, toylm.EOS]), ([1, 4], [8, 8, 8, 8, 8, toylm.EOS])])
    assert batch["labels"][0].tolist()[:5] == [IGNORE] * 4 + [7], "HINT: prompt tokens carry no loss."
    assert batch["labels"][0].tolist()[6:] == [IGNORE] * 2, "HINT: the repair must not add loss on padding."
