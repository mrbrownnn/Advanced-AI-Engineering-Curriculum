"""Fine-tuning policies, load checks and paired evaluation (Lesson 3.7). You write this file.

The encoder is toyssl.ToyEncoder: `front` is the convolutional feature encoder, `blocks` is
the list of Transformer blocks, `position` and `masked_spec_embed` belong to the Transformer
part. The CTC blank is index 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from toyssl import make_block


@dataclass(frozen=True)
class Policy:
    """Provided. head_only_steps: number of first steps that train only the new head."""
    name: str
    head_only_steps: int = 20
    freeze_front: bool = True
    reinit_top: int = 0
    mask_time_prob: float = 0.05


def set_trainable(encoder, head, policy: Policy, step: int) -> None:
    """Set requires_grad on every parameter for this step (steps count from 0).

    The head always trains. Everything else is frozen during the first head_only_steps steps.
    After that the Transformer part trains; the front trains only if the policy does not freeze it.
    """
    started = step >= policy.head_only_steps
    for p in head.parameters():
        p.requires_grad_(True)
    for name, p in encoder.named_parameters():
        p.requires_grad_(started and not (policy.freeze_front and name.startswith("front.")))


def reinit_top(encoder, k: int, seed: int) -> None:
    """Replace the last k Transformer blocks by freshly initialized ones, in place.

    Keep every other weight bit for bit. k = 0 changes nothing. The new weights depend only
    on `seed`, and the caller's global random state must be the same afterwards.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for i in range(len(encoder.blocks) - k, len(encoder.blocks)):
            encoder.blocks[i] = make_block()


def ctc_frames_needed(labels) -> int:
    """Smallest number of frames for which CTC can emit this label sequence."""
    labels = [int(v) for v in labels]
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))


def greedy_decode(logits) -> list[int]:
    """Best label per frame, repeats merged, blanks (0) removed. logits: (frames, classes)."""
    best = logits.argmax(-1).tolist()
    return [v for i, v in enumerate(best) if v != 0 and (i == 0 or v != best[i - 1])]


def tensor_report(t) -> dict:
    """{"min", "max", "nan", "inf"}: extremes of the finite values, and counts of NaN and of +-inf.

    If no value is finite, min and max are None.
    """
    finite = t[torch.isfinite(t)]
    return {"min": float(finite.min()) if len(finite) else None, "max": float(finite.max()) if len(finite) else None,
            "nan": int(torch.isnan(t).sum()), "inf": int(torch.isinf(t).sum())}


def load_problems(missing_keys, state, limit: float = 1e3) -> list[str]:
    """Sorted names of tensors that must stop a fine-tuning run.

    missing_keys: parameter names that the checkpoint did not contain
    state: the state dict after loading
    A tensor is a problem if it was missing, holds NaN or inf, or has an absolute value above limit.
    """
    bad = set(missing_keys)
    for name, t in state.items():
        r = tensor_report(t)
        if r["nan"] or r["inf"] or max(abs(r["min"] or 0), abs(r["max"] or 0)) > limit:
            bad.add(name)
    return sorted(bad)


def paired_bootstrap(edits_a, edits_b, ref_lengths, rng: np.random.Generator, draws: int = 1000):
    """(difference, low, high): error rate of A minus error rate of B, with a 95% percentile interval.

    edits_a[i], edits_b[i] are the edits of the two systems on test utterance i, which has
    ref_lengths[i] reference symbols. Resample utterances with replacement, the same draw for
    A, B and the lengths, and recompute the corpus error rates each time.
    """
    d, n = np.asarray(edits_a, float) - np.asarray(edits_b, float), np.asarray(ref_lengths, float)
    pick = rng.integers(0, len(d), (draws, len(d)))
    low, high = np.quantile(d[pick].sum(1) / n[pick].sum(1), [0.025, 0.975])
    return float(d.sum() / n.sum()), float(low), float(high)
