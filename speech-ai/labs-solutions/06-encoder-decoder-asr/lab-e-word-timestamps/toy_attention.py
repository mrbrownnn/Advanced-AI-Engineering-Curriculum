"""Provided. Synthetic utterances with exact word times, cross-attention maps and CTC posteriors.

NOT Whisper and not a trained aligner. A clip is a list of words with known times. For
each clip the generator writes

- one attention matrix per (layer, head), rows = [prefix token, text tokens, end token];
- CTC-style log-probabilities per 20 ms frame, for forced alignment.

Only some heads follow the audio; the others look anywhere. A tracking head puts a bump of
weight on the span of its token, with a head-specific lag and random wobble, over a noisy
floor. There is NO rule about pauses or window edges: nobody speaks in a pause, so no bump
falls there. What the aligner does with these positions is the aligner's own doing.
All sizes in `Shape` are invented.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAYERS, HEADS = 4, 6
# Which heads follow the audio, per checkpoint. BASE_HEADS is also the list shipped with "base".
TRACKING = {"base": [(2, 1), (2, 4), (3, 0), (3, 2)], "tuned": [(1, 3), (2, 4), (3, 1), (3, 5)]}
BASE_HEADS = TRACKING["base"]
LABELS = 30                 # CTC labels 1..30, blank 0


@dataclass(frozen=True)
class Shape:
    lag_s: float = 0.03          # spread of the per-head lag
    wobble_s: float = 0.03       # spread of each bump's center
    width_s: float = 0.05        # added to half the token length
    floor: float = 0.06          # mean noise floor against a bump height of 1
    ctc_delay_s: float = 0.03    # a CTC label rises this long after the token starts
    ctc_noise: float = 0.8


@dataclass(frozen=True)
class Clip:
    starts: np.ndarray           # reference word times, seconds
    ends: np.ndarray
    tokens: list[int]            # labels 1..LABELS
    word_of_token: list[int]
    token_spans: list[tuple[float, float]]
    positions: int               # encoder positions with audio

    @property
    def row_spans(self):
        """Reference spans for all matrix rows, prefix and end rows included."""
        return [(0.0, self.starts[0]), *self.token_spans, (self.ends[-1], self.positions / 50)]


def make_clip(seed: int, words: int = 24, pause: float = 0.12, extra_pause: float = 0.0) -> Clip:
    """Words of 0.2-0.6 s with 1-3 tokens. A share `pause` of gaps is 0.5-2 s long.

    extra_pause adds that many seconds before the middle word and changes nothing else, so
    that clips with the same seed can be compared in pairs.
    """
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.1, 1.5)
    starts, ends, tokens, owner, spans = [], [], [], [], []
    for w in range(words):
        gap = rng.uniform(0.5, 2.0) if rng.random() < pause else rng.uniform(0.0, 0.08)
        t += (gap if w else 0) + (extra_pause if w == words // 2 else 0)
        n, length = int(rng.integers(1, 4)), rng.uniform(0.2, 0.6)
        cuts = t + length * np.r_[0, np.cumsum(rng.dirichlet(np.full(n, 8.0)))]
        starts.append(t)
        ends.append(cuts[-1])
        for k in range(n):
            tokens.append(int(rng.integers(1, LABELS + 1)))
            owner.append(w)
            spans.append((cuts[k], cuts[k + 1]))
        t = cuts[-1]
    return Clip(np.array(starts), np.array(ends), tokens, owner, spans, int((t + rng.uniform(0.2, 1.0)) * 50))


def attention(clip: Clip, checkpoint: str, seed: int, shape: Shape = Shape()) -> dict:
    """{(layer, head): weights of shape (tokens + 2, positions)}; each row sums to 1."""
    out, at = {}, (np.arange(clip.positions) + 0.5) / 50
    for layer in range(LAYERS):
        for head in range(HEADS):
            rng = np.random.default_rng([seed, layer, head])
            lag = np.random.default_rng([layer, head]).normal(0, shape.lag_s)     # fixed for a head
            w = shape.floor * rng.gamma(1.0, 1.0, (len(clip.tokens) + 2, clip.positions))
            if (layer, head) in TRACKING[checkpoint]:
                for row, (a, b) in enumerate(clip.token_spans, start=1):
                    center = (a + b) / 2 + lag + rng.normal(0, shape.wobble_s)
                    w[row] += np.exp(-0.5 * ((at - center) / ((b - a) / 2 + shape.width_s)) ** 2)
            else:
                for row in range(len(w)):                       # looks at some place, not the right one
                    w[row] += np.exp(-0.5 * ((at - rng.uniform(0, at[-1])) / 0.3) ** 2)
            out[layer, head] = w / w.sum(1, keepdims=True)
    return out


def ctc_log_probs(clip: Clip, seed: int, shape: Shape = Shape()) -> np.ndarray:
    """(positions, LABELS + 1). Blank wins in silence and just after each token start."""
    rng = np.random.default_rng([seed, 99])
    z = rng.normal(0, shape.ctc_noise, (clip.positions, LABELS + 1))
    z[:, 0] += 5
    at = (np.arange(clip.positions) + 0.5) / 50
    for (a, b), label in zip(clip.token_spans, clip.tokens):
        rise = min(a + max(0.0, rng.normal(shape.ctc_delay_s, shape.ctc_delay_s / 2)), b - 0.02)
        on = (at >= rise) & (at < b)
        z[on, label] += 7
    return z - np.log(np.exp(z).sum(1, keepdims=True))
