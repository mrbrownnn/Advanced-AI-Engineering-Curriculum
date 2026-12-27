"""PROVIDED. A toy speech source and a toy re-decoding recogniser. Read it; do not edit it.

There is no audio and no model here. A "recording" is a list of words with start and end
times. The recogniser returns what an offline model *might* return for the audio between
`buffer_start` and `now`. Its behaviour rests on these assumptions, all of them ours:

* a word whose end has not been heard is decoded as a cut word, written "tasu-";
* a finished word needs a random amount of later audio before its text settles. Until then
  its text is wrong, and the wrong text can differ from one update to the next;
* a small share of words is wrong forever (the errors of the offline model);
* word times carry Gaussian noise;
* the cross-attention for a word peaks at a fixed fraction of the word (`attn_pos`).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

FRAME_S = 0.02          # one encoder frame, as in README Lesson 11.3
_SYL = ["ta", "su", "ki", "mo", "re", "na", "lo", "vi", "pe", "du", "ga", "zi"]


@dataclass(frozen=True)
class Word:
    start: float        # seconds from the start of the recording
    end: float
    text: str
    attn_s: float = 0.0  # where the decoder's cross-attention peaks, seconds (hypotheses only)


@dataclass(frozen=True)
class Hypothesis:
    words: tuple        # Word, in order, absolute times
    ends_mid_word: bool  # verdict of a truncation detector on the buffer end


def make_speech(seed: int, duration_s: float, cut_every: float | None = None,
                repeat_share: float = 0.04) -> list[Word]:
    """Seeded word list. `cut_every=C` places a word across every multiple of C seconds."""
    rng = random.Random(seed)
    out, t, boundary = [], 0.3, cut_every
    while t < duration_s:
        d = rng.uniform(0.18, 0.60)
        if cut_every and t + d + 0.02 >= boundary - 0.1:     # next word: centred on the boundary
            t, boundary = max(t, boundary - d / 2), boundary + cut_every
        text = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 4)))
        if out and rng.random() < repeat_share:
            text = out[-1].text                               # people do repeat words
        out.append(Word(t, t + d, text))
        t += d + (rng.uniform(0.6, 2.5) if rng.random() < 0.08 else rng.uniform(0.02, 0.12))
    return out


class ToyRecognizer:
    def __init__(self, speech, seed=0, settle_s=0.15, offline_error=0.03, time_noise_s=0.04, attn_pos=0.6):
        rng = random.Random(seed + 1000)
        self.speech, self.seed, self.attn_pos = speech, seed, attn_pos
        self.need = [rng.expovariate(1 / settle_s) if settle_s else 0.0 for _ in speech]
        self.bad = [rng.random() < offline_error for _ in speech]
        self.noise = time_noise_s

    def _wrong(self, i, key):
        text = self.speech[i].text
        return text[:-2] + random.Random(f"{self.seed}/{i}/{key}").choice([s for s in _SYL if s != text[-2:]])

    def decode(self, buffer_start: float, now: float) -> Hypothesis:
        words, mid = [], False
        for i, w in enumerate(self.speech):
            if w.start + 0.08 > now:
                break
            if (w.start + w.end) / 2 < buffer_start:
                continue                                     # trimmed away
            rng = random.Random(f"{self.seed}/{i}/{now:.3f}")
            heard = min(now, w.end)
            start, end = w.start + rng.gauss(0, self.noise), heard + rng.gauss(0, self.noise)
            if now < w.end:
                mid = True
                share = (now - w.start) / (w.end - w.start)
                text = w.text[:max(2, 2 * int(share * len(w.text) / 2))] + "-"
            elif self.bad[i]:
                text = self._wrong(i, "offline")
            elif now - w.end < self.need[i]:
                text = self._wrong(i, f"{now:.3f}")
            else:
                text = w.text
            words.append(Word(start, max(end, start + 0.02), text,
                              w.start + self.attn_pos * (heard - w.start)))
        return Hypothesis(tuple(words), mid)

    def offline(self) -> list[str]:
        """The transcript of the whole recording: the reference point for streaming WER."""
        return [w.text for w in self.decode(0.0, self.speech[-1].end + 60.0).words]


def compute_time(n_words: int, encoder_s=0.12, per_word_s=0.004) -> float:
    """Assumed t_c of one update: padded encoder (constant) plus decoder (per decoded word)."""
    return encoder_s + per_word_s * n_words
