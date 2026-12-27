"""Provided. A tiny recognizer for the synthetic words, plus word error rate and a paired interval.

It is a 3-layer convolution over frames, trained by train_toy_asr.py. It stands in for a
checkpoint: it expects the features it was trained on. Its error rates say nothing about
any real recognizer.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch
from torch import nn

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"


def build(n_mels: int, n_classes: int = 11) -> nn.Module:
    return nn.Sequential(nn.Conv1d(n_mels, 24, 3, padding=1), nn.ReLU(), nn.Conv1d(24, 24, 9, padding=4), nn.ReLU(),
                         nn.Conv1d(24, n_classes, 9, padding=4))


def load(n_mels: int) -> nn.Module:
    torch.set_num_threads(1)
    net = build(n_mels)
    with np.load(FIXTURES / f"toy_asr_{n_mels}.npz") as f:
        net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


@torch.no_grad()
def transcribe(net: nn.Module, feats: np.ndarray, min_run: int = 4) -> list[int]:
    """feats [mel bins, frames] to word ids. Class 0 is silence. Raises on a wrong bin count."""
    best = net(torch.as_tensor(feats, dtype=torch.float32)[None])[0].argmax(0).tolist()
    words, start = [], 0
    for t in range(1, len(best) + 1):
        if t == len(best) or best[t] != best[start]:
            if best[start] and t - start >= min_run:
                words.append(best[start])
            start = t
    return words


def word_errors(ref: list[int], hyp: list[int]) -> int:
    """Edit distance: substitutions + deletions + insertions."""
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, b in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (a != b))
    return row[-1]


def paired_wer(errors_a, errors_b, words, seed: int = 0) -> dict:
    """WER of a and b on the same clips, and b - a with a 95% bootstrap interval over clips."""
    a, b, n = (np.asarray(v, float) for v in (errors_a, errors_b, words))
    pick = np.random.default_rng(seed).integers(0, len(n), (2000, len(n)))
    diff = (b - a)[pick].sum(1) / n[pick].sum(1)
    low, high = np.quantile(diff, [0.025, 0.975])
    return {"wer_a": float(a.sum() / n.sum()), "wer_b": float(b.sum() / n.sum()),
            "difference": float((b - a).sum() / n.sum()),
            "ci95": [float(low), float(high)]}
