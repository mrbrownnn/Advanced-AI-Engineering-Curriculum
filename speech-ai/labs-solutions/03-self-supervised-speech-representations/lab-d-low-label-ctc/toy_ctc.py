"""Provided. Checkpoint loading, CTC training and scoring on the synthetic language.

The label budgets of 6 to 1 stand for the 1 h and 10 min subsets of §06. They are utterance
counts of a toy, not hours of speech.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F
from torch import nn

from finetune import Policy, greedy_decode, reinit_top, set_trainable
from toyssl import PHONES, WIDTH, ToyEncoder, World, load_state, span_mask

FRAMES = 40


def edit_distance(ref, hyp) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        diagonal, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (r != h))
    return row[-1]


def load_for_finetuning(name: str, has_mask_vector: bool = True, fixed_library: bool = False):
    """Return (encoder, missing keys). SIMULATES the loading behaviour described in Lesson 3.7.

    has_mask_vector=False removes `masked_spec_embed` from the checkpoint, like
    facebook/wav2vec2-base-960h. The old library then leaves leftover memory in the tensor;
    here that memory is imitated with fixed values. The fixed library initializes it.
    """
    state, encoder, missing = load_state(name), ToyEncoder(), []
    if not has_mask_vector:
        missing = ["masked_spec_embed"]
        if fixed_library:
            fresh = torch.rand(WIDTH, generator=torch.Generator().manual_seed(0))
        else:
            fresh = torch.zeros(WIDTH)
            fresh[3], fresh[17], fresh[30] = 3e35, float("nan"), -2e35
        state["masked_spec_embed"] = fresh
    encoder.load_state_dict(state)
    return encoder, missing


def dataset(world: World, n: int, seed: int):
    """(x, transcripts). Labels are phone + 1, because 0 is the blank."""
    x, phones, _ = world.sample(n, FRAMES, torch.Generator().manual_seed(seed))
    return x, [torch.unique_consecutive(p) + 1 for p in phones]


def finetune(encoder, policy: Policy, x, transcripts, seed: int, steps: int = 100, batch: int = 6) -> dict:
    """Train in place. Return the head, the realized masked fraction, the last loss, and seconds."""
    start = time.perf_counter()
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    reinit_top(encoder, policy.reinit_top, seed)
    head = nn.Linear(WIDTH, PHONES + 1)
    optimizer = torch.optim.Adam([{"params": head.parameters(), "peak": 1e-2}, {"params": encoder.parameters(), "peak": 1e-3}])
    masked = []
    for step in range(steps):
        set_trainable(encoder, head, policy, step)
        for group in optimizer.param_groups:
            group["lr"] = group["peak"] * (1 - step / steps)
        pick = torch.randint(0, len(x), (batch,), generator=g)
        mask = span_mask(batch, FRAMES, policy.mask_time_prob, 5, g) if policy.mask_time_prob else None
        masked.append(float(mask.float().mean()) if mask is not None else 0.0)
        logp = head(encoder(x[pick], mask)).log_softmax(-1).transpose(0, 1)
        targets = [transcripts[i] for i in pick]
        loss = F.ctc_loss(logp, torch.cat(targets), torch.full((batch,), FRAMES), torch.tensor([len(t) for t in targets]))
        if not math.isfinite(float(loss.detach())):
            return {"head": head, "masked": masked[-1], "loss": float("nan"), "failed_at": step,
                    "seconds": time.perf_counter() - start}
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in [*encoder.parameters(), *head.parameters()] if p.grad is not None], 1.0)
        optimizer.step()
    return {"head": head, "masked": sum(masked) / steps, "loss": float(loss.detach()), "failed_at": None,
            "seconds": time.perf_counter() - start}


@torch.no_grad()
def score(encoder, head, x, transcripts) -> list[int]:
    """Edits per test utterance, greedy decoding, no language model."""
    return [edit_distance(t.tolist(), greedy_decode(row)) for t, row in zip(transcripts, head(encoder(x)))]
