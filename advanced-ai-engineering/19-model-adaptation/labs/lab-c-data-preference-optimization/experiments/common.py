"""Shared set-up for the Lab C experiment scripts. Provided."""
import pathlib
import sys

import numpy as np
import torch

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402
import toylm  # noqa: E402
import toyworld as w  # noqa: E402

labkit.use_impl(LAB)
from losses import masked_mean_loss, response_mask  # noqa: E402


def tensors(pairs):
    """(prompt, response) lists -> ids, response mask, mask of all real targets."""
    ids = toylm.pad([[*p, *r] for p, r in pairs])
    prompt, total = [len(p) for p, _ in pairs], [len(p) + len(r) for p, r in pairs]
    return ids, response_mask(prompt, total, ids.shape[1]), response_mask([1] * len(pairs), total, ids.shape[1])


def batches(items, size, rng):
    order = rng.permutation(len(items))
    for i in range(0, len(order), size):
        yield [items[j] for j in order[i:i + size]]


def sft(pairs, *, epochs, seed, mask_prompt=True, lr=1e-3, model=None):
    """Full fine-tuning with your masked loss, from the base model unless another one is given."""
    model = model or toylm.load_base()
    opt, rng = torch.optim.Adam(model.parameters(), lr=lr), np.random.default_rng(seed)
    for _ in range(epochs):
        for chosen in batches(pairs, 32, rng):
            ids, response, every = tensors(chosen)
            loss = masked_mean_loss(model(ids), ids, response if mask_prompt else every)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def accuracy(model, pairs, new_tokens=14):
    return float(w.grade(toylm.generate(model, [p for p, _ in pairs], new_tokens), pairs).mean())
