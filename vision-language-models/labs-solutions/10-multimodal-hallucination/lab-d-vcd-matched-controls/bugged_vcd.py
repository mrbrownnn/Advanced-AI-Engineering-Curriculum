"""Decoding loop for visual contrastive decoding with two branches and their caches.

Provided. It uses your contrast() through the `combine` argument.
"""
from __future__ import annotations

import torch

import toy_world as W


class Step:
    """Logits of the last position, and the cache and text position after this step."""

    def __init__(self, model, tokens, past, start):
        cache = past.repeat(1)                        # past stays as it was
        self.logits = model(tokens, cache=cache, text_start=start)[:, -1]
        self.past, self.start = cache, start + tokens.shape[1]


def prefill(model, images, per_image):
    cache = model.new_cache()
    model(images=images, cache=cache)
    return cache.repeat(per_image)


def next_inputs(inputs, step):
    """Model inputs of the next step."""
    inputs = dict(inputs)
    inputs["past"], inputs["start"] = step.past, step.start
    return inputs


@torch.no_grad()
def vcd_generate(model, prompts, images, distorted, combine, per_image: int = 1, max_new: int = 48,
                 sample_seed: int | None = None, trace: list | None = None) -> list[str]:
    """Texts for equally long prompts. combine(clean, noisy) returns the logits to decode from.

    images, distorted: (B, 32, 32, 3) with len(prompts) == B * per_image. Greedy unless sample_seed is given.
    trace: optional list; receives (clean logits, noisy logits, unfinished rows) of every step.
    """
    gen = None if sample_seed is None else torch.Generator().manual_seed(sample_seed)
    inputs = {"past": prefill(model, images, per_image), "start": 0}
    inputs_cd = {"past": prefill(model, distorted, per_image), "start": 0}
    tokens, out = torch.tensor(prompts), []
    done = torch.zeros(len(tokens), dtype=torch.bool)
    for _ in range(max_new):
        step = Step(model, tokens, **inputs)
        step_cd = Step(model, tokens, **inputs_cd)
        if trace is not None:
            trace.append((step.logits, step_cd.logits, ~done))
        logits = combine(step.logits, step_cd.logits)
        nxt = logits.argmax(-1) if gen is None else torch.multinomial(logits.softmax(-1), 1, generator=gen)[:, 0]
        nxt[done] = W.PAD
        out.append(nxt)
        done = done | (nxt == W.EOS)
        if done.all():
            break
        tokens = nxt[:, None]
        inputs = next_inputs(inputs, step)
        inputs_cd = next_inputs(inputs_cd, step_cd)
    return [W.decode([t for t in row if t != W.PAD]) for row in torch.stack(out, 1).tolist()]
