"""Batch collator for SFT, written for speed: no Python loop over label positions.

The serving tokenizer defines no padding token, so batches are padded with the
end-of-sequence id, as the serving stack does. labels follow the usual convention:
labels[i, t] is the token at position t, or IGNORE where no loss is wanted. The training
loop shifts them by one position.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from toylm import EOS

IGNORE = -100
PAD_ID = EOS


def collate(examples) -> dict[str, torch.Tensor]:
    """examples: list of (prompt, response) token lists. Returns ids and labels, both [N, T]."""
    width = max(len(p) + len(r) for p, r in examples)
    ids = torch.tensor([[*p, *r] + [PAD_ID] * (width - len(p) - len(r)) for p, r in examples])
    prompt_lengths = torch.tensor([len(p) for p, _ in examples])
    total_lengths = torch.tensor([len(p) + len(r) for p, r in examples])
    positions = torch.arange(width)[None]
    labels = ids.clone()
    labels[positions < prompt_lengths[:, None]] = IGNORE
    labels[positions >= total_lengths[:, None]] = IGNORE     # by length: the pad id is also a real token
    return {"ids": ids, "labels": labels}


def collated_loss(model, batch) -> torch.Tensor:
    """Token-mean cross-entropy over the labels that are not IGNORE."""
    logits = model(batch["ids"])[:, :-1]
    return F.cross_entropy(logits.flatten(0, 1), batch["labels"][:, 1:].flatten(), ignore_index=IGNORE)
