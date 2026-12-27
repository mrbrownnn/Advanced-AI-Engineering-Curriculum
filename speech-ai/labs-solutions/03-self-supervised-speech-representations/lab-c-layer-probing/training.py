"""Provided. Frozen feature extraction and the probe training loop. Uses your probes.py."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from probes import WeightedProbe, collapse, error_rate, fit_scaler, layer_weights
from toyssl import PHONES, SPEAKERS, World


@torch.no_grad()
def extract(encoder, world: World, seed: int, train: int = 240, test: int = 120, frames: int = 40) -> dict:
    """Frozen states and labels. A seed fixes both splits; train and test share no utterance."""
    g = torch.Generator().manual_seed(500 + seed)
    out = {}
    for split, n in (("train", train), ("test", test)):
        x, phones, speaker = world.sample(n, frames, g)
        out[split] = {"states": encoder.hidden_states(x), "phone": phones, "speaker": speaker}
    return out


def fit(data: dict, task: str, layers=slice(None), steps: int = 120, seed: int = 0, normalize: bool = True) -> dict:
    """Train one probe on the chosen layers. task: "phone" or "speaker".

    Return train_loss (nats), error (phone error rate, or 1 - speaker accuracy), and the learned layer weights.
    """
    train, test = data["train"]["states"][layers], data["test"]["states"][layers]
    if normalize:
        mean, std = fit_scaler(train)
        train, test = (train - mean) / std, (test - mean) / std
    pool = task == "speaker"
    torch.manual_seed(seed)
    probe = WeightedProbe(len(train), train.shape[-1], SPEAKERS if pool else PHONES, pool)
    optimizer = torch.optim.Adam([{"params": probe.linear.parameters(), "lr": 0.03}, {"params": [probe.w], "lr": 0.05}])
    target = data["train"][task].flatten()
    for _ in range(steps):
        loss = F.cross_entropy(probe(train).flatten(0, -2), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        guess, truth = probe(test).argmax(-1), data["test"][task]
        weights = layer_weights(probe.w).tolist()
    if pool:
        error = float((guess != truth).float().mean())
    else:
        error = error_rate([collapse(t) for t in truth], [collapse(p) for p in guess])
    return {"train_loss": float(loss.detach()), "error": error, "weights": weights}
