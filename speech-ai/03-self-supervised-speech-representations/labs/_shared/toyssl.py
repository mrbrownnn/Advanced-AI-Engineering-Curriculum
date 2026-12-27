"""Toy self-supervised encoders on synthetic feature sequences. Provided plumbing for labs C and D.

A "phone" is held for a few frames. It has four variants, each a fixed random vector, and the
previous phone selects the variant, as coarticulation does. So one linear map of a single
frame cannot name the phone well. A "speaker" is a parameter set: an
offset and a per-dimension gain. A frame is gain * phone + offset + noise. The encoder is
a small Transformer pre-trained to predict offline cluster ids of masked frames, as HuBERT
does (Lesson 3.5). The "denoise" recipe corrupts 20% of the inputs and keeps the clean
labels, as WavLM does. Nothing here is a released model or real speech.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PHONES, SPEAKERS, FEATURES, WIDTH, LAYERS, CLUSTERS = 12, 16, 24, 48, 6, 48
VARIANTS = 4


class World:
    """The synthetic language: phone vectors, speaker parameter sets, and a sampler."""

    def __init__(self, seed: int = 0, noise: float = 0.8):
        g = torch.Generator().manual_seed(seed)
        self.phone = torch.randn(PHONES, VARIANTS, FEATURES, generator=g)
        self.offset = 0.25 * torch.randn(SPEAKERS, FEATURES, generator=g)
        self.gain = 1 + 0.2 * torch.randn(SPEAKERS, FEATURES, generator=g)
        self.next_phone = torch.softmax(1.5 * torch.randn(PHONES, PHONES, generator=g), 1)
        self.next_phone.fill_diagonal_(0)           # a phone never follows itself
        self.noise = noise

    def sample(self, n: int, frames: int, g: torch.Generator):
        """Return (x, phones, speaker): (n, frames, FEATURES), (n, frames), (n,)."""
        speaker = torch.randint(0, SPEAKERS, (n,), generator=g)
        phones = torch.empty(n, frames, dtype=torch.long)
        variant = torch.empty(n, frames, dtype=torch.long)
        now, shape = (torch.randint(0, high, (n,), generator=g) for high in (PHONES, VARIANTS))
        left = torch.randint(3, 8, (n,), generator=g)
        for t in range(frames):
            fresh = torch.multinomial(self.next_phone[now], 1, generator=g)[:, 0]
            shape = torch.where(left == 0, now % VARIANTS, shape)
            now = torch.where(left == 0, fresh, now)
            left = torch.where(left == 0, torch.randint(3, 8, (n,), generator=g), left) - 1
            phones[:, t], variant[:, t] = now, shape
        clean = self.gain[speaker][:, None] * self.phone[phones, variant] + self.offset[speaker][:, None]
        return clean + self.noise * torch.randn(clean.shape, generator=g), phones, speaker


class ToyEncoder(nn.Module):
    """front (convolutional feature encoder) -> positions -> LAYERS Transformer blocks."""

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.front = nn.Sequential(nn.Conv1d(FEATURES, WIDTH, 3, padding=1), nn.GELU())
        self.position = nn.Conv1d(WIDTH, WIDTH, 9, padding=4, groups=WIDTH)
        self.masked_spec_embed = nn.Parameter(torch.randn(WIDTH))
        self.blocks = nn.ModuleList(make_block() for _ in range(LAYERS))

    def hidden_states(self, x, mask=None):
        """(LAYERS + 1, batch, frames, WIDTH). State 0 is the output of the front, before positions."""
        h = self.front(x.transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            h = torch.where(mask[..., None], self.masked_spec_embed, h)
        states = [h]
        h = h + self.position(h.transpose(1, 2)).transpose(1, 2)
        for block in self.blocks:
            h = block(h)
            states.append(h)
        return torch.stack(states)

    def forward(self, x, mask=None):
        return self.hidden_states(x, mask)[-1]


def make_block() -> nn.Module:
    """A freshly initialized Transformer block. Uses the global torch seed."""
    return nn.TransformerEncoderLayer(WIDTH, 4, 2 * WIDTH, dropout=0.0, activation="gelu",
                                      batch_first=True, norm_first=True)


def span_mask(n: int, frames: int, mask_prob: float, span: int, g: torch.Generator):
    """(n, frames) boolean mask in the library convention (Lesson 3.3)."""
    starts = torch.rand(n, frames, generator=g) < mask_prob / span
    mask = starts.clone()
    for shift in range(1, span):
        mask[:, shift:] |= starts[:, :-shift]
    return mask


def kmeans(x, k: int, g: torch.Generator, rounds: int = 12):
    centres = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(rounds):
        label = torch.cdist(x, centres).argmin(1)
        for c in range(k):
            if (label == c).any():
                centres[c] = x[label == c].mean(0)
    return centres


def corrupt(x, g: torch.Generator, noise_share: float = 0.1):
    """WavLM-style: 20% of utterances get noise or a second utterance over under half of their frames."""
    x, n, frames = x.clone(), len(x), x.shape[1]
    other = x[torch.randperm(n, generator=g)]
    for i in (torch.rand(n, generator=g) < 0.2).nonzero()[:, 0].tolist():
        length = int(torch.randint(frames // 4, frames // 2, (1,), generator=g))
        start = int(torch.randint(0, frames - length, (1,), generator=g))
        region = slice(start, start + length)
        noisy = float(torch.rand(1, generator=g)) < noise_share
        x[i, region] += torch.randn(length, FEATURES, generator=g) if noisy else 0.7 * other[i, region]
    return x


def pretrain(world: World, recipe: str = "cluster", seed: int = 0, steps: int = 800) -> ToyEncoder:
    """Masked prediction of offline cluster ids. recipe: "cluster" or "denoise"."""
    if recipe not in ("cluster", "denoise"):
        raise ValueError(recipe)
    g = torch.Generator().manual_seed(1000 + seed)
    centres = kmeans(world.sample(60, 60, g)[0].flatten(0, 1), CLUSTERS, g)
    model = ToyEncoder(seed)
    head = nn.Linear(WIDTH, CLUSTERS)
    params = [*model.parameters(), *head.parameters()]
    optimizer = torch.optim.Adam(params, lr=2e-3)
    for step in range(steps):
        x = world.sample(12, 60, g)[0]
        target = torch.cdist(x, centres).argmin(-1)
        mask = span_mask(12, 60, 0.6, 5, g)
        out = head(model(corrupt(x, g) if recipe == "denoise" else x, mask))
        loss = F.cross_entropy(out[mask], target[mask])
        for group in optimizer.param_groups:
            group["lr"] = 2e-3 * min(1, (step + 1) / 30) * (1 - step / steps)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
    model.pretrain_loss = float(loss.detach())
    return model.eval()


CHECKPOINTS = pathlib.Path(__file__).resolve().parent / "checkpoints"


def save_checkpoint(model: ToyEncoder, name: str) -> None:
    CHECKPOINTS.mkdir(exist_ok=True)
    np.savez_compressed(CHECKPOINTS / f"{name}.npz",
                        **{k: v.numpy().astype("float16") for k, v in model.state_dict().items()})


def load_state(name: str) -> dict[str, torch.Tensor]:
    """name: "toy-cluster" or "toy-denoise". Weights are stored in half precision."""
    with np.load(CHECKPOINTS / f"{name}.npz", allow_pickle=False) as f:
        return {k: torch.from_numpy(f[k]).float() for k in f.files}


def load_encoder(name: str) -> ToyEncoder:
    model = ToyEncoder()
    model.load_state_dict(load_state(name))
    return model.eval()


if __name__ == "__main__":      # regenerates both files in about a minute
    torch.set_num_threads(1)
    for recipe in ("cluster", "denoise"):
        encoder = pretrain(World(), recipe)
        save_checkpoint(encoder, f"toy-{recipe}")
        print(f"toy-{recipe}: last masked loss {encoder.pretrain_loss:.2f} nats, chance {math.log(CLUSTERS):.2f}")
