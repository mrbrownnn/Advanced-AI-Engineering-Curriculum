"""Lab D plumbing: synthetic token features, two text domains, the trained toy, and a beam search.
Not part of any exercise.

There is no audio. One frame stands for an 80 ms encoder frame. 20 tokens come in pairs with
nearly equal feature vectors, so text statistics must decide between the two. The conventions
follow the NeMo counting in Lesson 5.5: 20 pieces, blank at index 20, then 5 duration logits.
"""
from __future__ import annotations

import pathlib

import numpy as np

VOCAB, BLANK, DURATIONS, DIM, FRAME_S = 20, 20, (0, 1, 2, 3, 4), 12, 0.08
CHECKPOINT = pathlib.Path(__file__).resolve().parents[1] / "lab-d-tdt-fusion" / "fixtures" / "toy_transducer.npz"
# Token holds in half frames (low, high) and the chance and length of a pause after a token.
SLICES = {"dense": ((1, 5), 0.1, (2, 5)), "normal": ((3, 10), 0.3, (2, 10)), "sparse": ((3, 10), 0.7, (10, 40))}


class Domains:
    """A source bigram chain, and a target domain that mixes it with five fixed three-token terms."""

    def __init__(self, seed: int = 5):
        rng = np.random.default_rng(seed)
        self.p = rng.dirichlet(np.full(VOCAB, 0.15), VOCAB)
        self.terms = []
        while len(self.terms) < 5:                     # terms use steps that are rare in the source text
            t = rng.integers(0, VOCAB, 3)
            if self.p[t[0], t[1]] < 0.01 and self.p[t[1], t[2]] < 0.01 and len(set(t.tolist())) == 3:
                self.terms.append(tuple(t.tolist()))

    def source(self, rng, low=6, high=14) -> list[int]:
        out = [int(rng.integers(VOCAB))]
        for _ in range(int(rng.integers(low, high)) - 1):
            out.append(int(rng.choice(VOCAB, p=self.p[out[-1]])))
        return out

    def target(self, rng) -> list[int]:
        out = []
        for _ in range(int(rng.integers(2, 4))):
            out += self.source(rng, 1, 5) + list(self.terms[rng.integers(5)])
        return out


def vectors() -> np.ndarray:
    rng = np.random.default_rng(17)
    base = rng.normal(0, 1, (VOCAB // 2, DIM - 1))
    delta = rng.normal(0, 0.28, base.shape)
    return np.stack([base + delta, base - delta], 1).reshape(VOCAB, DIM - 1)


def speak(tokens, rng, speed: str = "normal", noise: float = 0.55):
    """(features (T, DIM), onset frame of each token). Two onsets may fall into one frame."""
    hold, p_pause, pause = SLICES[speed]
    vec, half, onsets = vectors(), [np.zeros(DIM)] * int(rng.integers(2, 6)), []
    for k in tokens:
        onsets.append(len(half) // 2)
        n = int(rng.integers(*hold))
        half += [np.r_[1.5, vec[k]]] + [np.r_[0.0, vec[k]]] * (n - 1)
        if rng.random() < p_pause:
            half += [np.zeros(DIM)] * int(rng.integers(*pause))
    half += [np.zeros(DIM)] * (2 + len(half) % 2)
    x = np.stack(half).reshape(-1, 2, DIM).mean(1)
    return x + rng.normal(0, noise, x.shape), onsets


def dataset(n: int, seed: int, text, speed: str = "normal"):
    """n triples (tokens, features, onsets). `text` maps a generator to a token list."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        y = text(rng)
        out.append((y, *speak(y, rng, speed)))
    return out


def _conv(x, w, b):
    k = w.shape[2]
    x = np.pad(x, ((k // 2, k // 2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(x, k, axis=0)      # (T, channels, k)
    return np.einsum("tck,ock->to", frames, w, optimize=True) + b


class Toy:
    """The trained toy in NumPy: one encoder, one transducer head and one TDT head."""

    def __init__(self, path=CHECKPOINT):
        with np.load(path) as f:
            self.w = {k: f[k].astype(np.float64) for k in f.files}

    def encode(self, x, repeat: int = 1):
        """(T, DIM) -> (T, d). `repeat` runs the same work again, to stand for a larger encoder."""
        for _ in range(repeat):
            h = np.tanh(_conv(x, self.w["enc.c1.weight"], self.w["enc.c1.bias"]))
            h = h + np.tanh(_conv(h, self.w["enc.c2.weight"], self.w["enc.c2.bias"]))
        return h

    def logits(self, head: str, enc_t, context):
        """One joint call. head 'rnnt' gives 21 logits, 'tdt' 26. enc_t None removes the acoustics.
        context: all tokens so far; the network looks at the last two only."""
        w = self.w
        last = context[-1] if len(context) else BLANK
        prev = context[-2] if len(context) > 1 else BLANK
        h = w[f"{head}.e1.weight"][last] + w[f"{head}.e2.weight"][prev]
        if enc_t is not None:
            h = h + w[f"{head}.proj.weight"] @ enc_t
        return w[f"{head}.out.weight"] @ np.tanh(h + w[f"{head}.proj.bias"]) + w[f"{head}.out.bias"]

    def joint(self, head: str, enc):
        """The callable that the greedy decoders take: (frame index, tokens so far) -> logits."""
        return lambda t, context: self.logits(head, enc[t], context)


class TokenLM:
    """Add-k bigram over tokens."""

    def __init__(self, texts, k: float = 0.05):
        c = np.full((VOCAB + 1, VOCAB), k)
        for y in texts:
            for a, b in zip([BLANK] + list(y), y):
                c[a, b] += 1
        self.lp = np.log(c / c.sum(1, keepdims=True))

    def __call__(self, context) -> np.ndarray:
        return self.lp[context[-1] if len(context) else BLANK]


def beam_search(toy, enc, token_bonus, beam: int = 4, max_symbols: int = 3) -> list[int]:
    """Frame-synchronous transducer beam search on the 'rnnt' head.

    token_bonus(log_probs (V,), context) -> array (V,): the score of each token extension.
    Blank always keeps its plain log-probability. Equal token sequences are merged.
    """
    cache, hyps = {}, {(): 0.0}

    def expand(t, y):
        z = toy.logits("rnnt", enc[t], y)
        lp = z - np.logaddexp.reduce(z)
        return float(lp[BLANK]), token_bonus(lp[:VOCAB], y)

    for t in range(len(enc)):
        done: dict = {}
        active = hyps
        for step in range(max_symbols + 1):
            grown: dict = {}
            for y, s in active.items():
                blank, ext = expand(t, y)
                done[y] = np.logaddexp(done.get(y, -np.inf), s + blank)
                if step < max_symbols:
                    for k in np.argsort(-ext)[:beam]:
                        z = y + (int(k),)
                        grown[z] = np.logaddexp(grown.get(z, -np.inf), s + ext[k])
            floor = sorted(done.values())[-beam:][0] if len(done) >= beam else -np.inf
            active = {y: s for y, s in sorted(grown.items(), key=lambda kv: -kv[1])[:beam] if s > floor}
            if not active:
                break
        hyps = dict(sorted(done.items(), key=lambda kv: -kv[1])[:beam])
    return list(max(hyps, key=hyps.get))
