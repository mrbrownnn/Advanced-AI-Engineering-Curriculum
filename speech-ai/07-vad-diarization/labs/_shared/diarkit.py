"""Provided for LAB B. Synthetic speakers, sessions, a tiny encoder trainer, and VBx.

A "speaker" is a random offset and a random spread on 20 feature dimensions. A frame is
    phone mean (shared by all speakers) + speaker offset + speaker spread * noise.
Phones last about 80 ms, so a short turn holds few phones and its average is noisy for a
reason that also exists in real speech. No recording and no real voice is involved.
Rates are 100 frames per second.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

torch.set_num_threads(1)
DIM, PHONES, RATE = 20, 12, 100
_PHONE_MEANS = np.random.default_rng(99).normal(0, 1.0, (PHONES, DIM))


@dataclass(frozen=True)
class Speaker:
    offset: np.ndarray       # [DIM]
    spread: np.ndarray       # [DIM]


def make_speaker(rng, near: Speaker | None = None, closeness: float = 0.0) -> Speaker:
    """A random speaker. With `near`, mix that speaker's parameters in (closeness 1 = a copy)."""
    s = Speaker(rng.normal(0, 0.45, DIM), np.exp(rng.normal(0, 0.25, DIM)))
    if near is None:
        return s
    c = closeness
    return Speaker(c * near.offset + (1 - c) * s.offset, near.spread**c * s.spread ** (1 - c))


def speak(rng, speaker: Speaker, frames: int):
    """[frames, DIM] feature frames of one speaker."""
    change = rng.random(frames) < 1 / 8
    change[0] = True
    phones = rng.integers(0, PHONES, frames)[np.maximum.accumulate(np.where(change, np.arange(frames), 0))]
    return _PHONE_MEANS[phones] + speaker.offset + speaker.spread * rng.normal(0, 1, (frames, DIM))


@dataclass
class Turn:
    speaker: int
    start: int               # frame
    end: int                 # frame, exclusive
    frames: np.ndarray       # [end - start, DIM], what the encoder hears
    clean: np.ndarray        # bool per frame: nobody else speaks

    @property
    def seconds(self) -> float:
        return (self.end - self.start) / RATE

    @property
    def overlap(self) -> float:
        return 1 - float(self.clean.mean())


def make_session(rng, speakers, n_turns: int = 40, short_share: float = 0.35, overlap_share: float = 0.3,
                 channel_shift=None) -> list[Turn]:
    """Turns with known boundaries, so every later error is an identity error.

    In overlap the encoder hears the average of both speakers' frames. channel_shift is an
    offset added to all frames in the second half of the session.
    """
    who, spans, at = [], [], 0
    for i in range(n_turns):
        options = [k for k in range(len(speakers)) if not who or k != who[-1]]
        who.append(i if i < len(speakers) else int(rng.choice(options)))      # everybody speaks once
        length = int(RATE * (rng.uniform(0.3, 1.0) if rng.random() < short_share else rng.uniform(1.5, 5.0)))
        start = at
        if spans and rng.random() < overlap_share:
            start = at - int(min(rng.uniform(0.2, 1.0) * RATE, 0.8 * (spans[-1][1] - spans[-1][0])))
            start = max(start, spans[-2][1] if len(spans) > 1 else 0)         # at most two at a time
        spans.append((start, start + length))
        at = max(at, start + length)
    own = [speak(rng, speakers[k], b - a) for k, (a, b) in zip(who, spans)]
    total, count = np.zeros((at, DIM)), np.zeros(at, int)
    for x, (a, b) in zip(own, spans):
        total[a:b] += x
        count[a:b] += 1
    mixed = total / np.maximum(count, 1)[:, None]
    if channel_shift is not None:
        mixed[at // 2:] += channel_shift
    return [Turn(k, a, b, mixed[a:b], count[a:b] == 1) for k, (a, b) in zip(who, spans)]


class Encoder(torch.nn.Module):
    """Frame layer, YOUR statistics pooling, linear projection."""

    def __init__(self, stats_pool, width: int = 48, out: int = 24):
        super().__init__()
        self.pool = stats_pool
        self.frame = torch.nn.Sequential(torch.nn.Linear(DIM, width), torch.nn.ReLU())
        self.project = torch.nn.Linear(2 * width, out)

    def forward(self, frames):
        """[batch, time, DIM] -> [batch, out], not normalized."""
        return self.project(self.pool(self.frame(frames)))

    @torch.no_grad()
    def embed(self, frames) -> np.ndarray:
        """[time, DIM] -> unit vector."""
        e = self(torch.tensor(np.asarray(frames), dtype=torch.float32)[None])[0].numpy().astype(float)
        return e / np.linalg.norm(e)


def train_encoder(stats_pool, aam_logits, *, speakers=200, crop=200, steps=300, seed=0) -> Encoder:
    """Train on 2 s single-speaker crops with YOUR margin logits. A few seconds."""
    rng = np.random.default_rng((seed, 1))
    torch.manual_seed(seed)
    pool = [make_speaker(rng) for _ in range(speakers)]
    data = torch.tensor(np.stack([[speak(rng, s, crop) for _ in range(8)] for s in pool]), dtype=torch.float32)
    model = Encoder(stats_pool)
    centres = torch.nn.Parameter(torch.randn(speakers, 24))
    opt = torch.optim.Adam([*model.parameters(), centres], 5e-3)
    for _ in range(steps):
        y = torch.randint(speakers, (64,))
        e = torch.nn.functional.normalize(model(data[y, torch.randint(8, (64,))]), dim=1)
        cos = e @ torch.nn.functional.normalize(centres, dim=1).T
        loss = torch.nn.functional.cross_entropy(aam_logits(cos, y), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.final_loss = float(loss.detach())
    return model.eval()


def fit_plda(embeddings, labels):
    """(project, phi). project() makes within-speaker covariance I and between-speaker diag(phi)."""
    x, labels = np.asarray(embeddings), np.asarray(labels)
    names = np.unique(labels)
    means = np.stack([x[labels == k].mean(0) for k in names])
    within = np.cov((x - means[np.searchsorted(names, labels)]).T) + 1e-6 * np.eye(x.shape[1])
    val, vec = np.linalg.eigh(within)
    white = vec / np.sqrt(val)
    phi, rot = np.linalg.eigh(np.cov((means @ white).T))
    centre, t = means.mean(0), white @ rot
    return (lambda e: (np.asarray(e) - centre) @ t), np.maximum(phi, 1e-6)


def vbx(initial, x, phi, fa: float = 1.0, fb: float = 1.0, stay: float = 0.0, iters: int = 20):
    """Toy VBx: refine integer labels `initial` for projected embeddings x [n, d].

    fa scales the evidence term and fb the speaker-model term (Lesson 7.4, CLM-032). `stay`
    is the chance that the next turn keeps the speaker; 0 means turns are exchangeable.
    A cluster that ends with no turn disappears, so VBx can lower the count, never raise it.
    """
    n, k = len(x), int(np.max(initial)) + 1
    gamma = 0.9 * np.eye(k)[np.asarray(initial)] + 0.1 / k
    prior, rho = np.full(k, 1 / k), x * np.sqrt(phi)
    for _ in range(iters):
        var = 1 / (1 + fa / fb * gamma.sum(0)[:, None] * phi)          # speaker posterior variance [k, d]
        mean = fa / fb * var * (gamma.T @ rho)
        ll = fa * (rho @ mean.T - 0.5 * (var + mean**2) @ phi)         # constant terms cancel
        lik = np.exp(ll - ll.max(1, keepdims=True)) + 1e-300
        move = stay * np.eye(k) + (1 - stay) * prior
        fwd, bwd = np.zeros((n, k)), np.ones((n, k))
        for t in range(n):
            fwd[t] = (prior if t == 0 else fwd[t - 1] @ move) * lik[t]
            fwd[t] /= fwd[t].sum()
        for t in range(n - 2, -1, -1):
            bwd[t] = move @ (lik[t + 1] * bwd[t + 1])
            bwd[t] /= bwd[t].sum()
        gamma = fwd * bwd
        gamma /= gamma.sum(1, keepdims=True)
        prior = gamma.sum(0) / n
    return np.unique(gamma.argmax(1), return_inverse=True)[1]
