"""Provided. A simulated long-form decoder. It is NOT Whisper and hears no audio.

A Recording is a timeline of utterances and non-speech spans. decode() returns what a
decoder would hand to transcribe(): tokens with timestamps, log-probabilities, and a
no-speech probability. The numbers in `Assume` are invented. They decide how often things
go wrong; your code decides what the control loop does about it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

EOT, TIMESTAMP_BEGIN = 50_257, 50_364     # ids of a 99-language checkpoint (Lesson 6.2)
FRAMES_PER_POSITION, WINDOW_FRAMES = 2, 3_000
PHRASES = ("thank you", "thanks for watching", "bye")
SHORT = ("yes", "no", "okay", "thank you", "bye", "right")
_COMMON = [a + b for a in "ba de ki lo mu na po ri sa tu ve zo".split() for b in "l n r s t ka mi to".split()]
VOCAB = sorted({w for p in (*PHRASES, *SHORT) for w in p.split()} | set(_COMMON))
_ids = np.random.default_rng(1).choice(EOT, len(VOCAB), replace=False)
WORD_ID = {w: int(i) for w, i in zip(VOCAB, _ids)}
ID_WORD = {i: w for w, i in WORD_ID.items()}


def to_text(ids) -> str:
    return " ".join(ID_WORD[i] for i in ids if i in ID_WORD)


@dataclass(frozen=True)
class Assume:
    """Invented rates. Change them and see which conclusions survive."""
    word_error: float = 0.05           # substitution rate at temperature 0, greedy
    beam_gain: float = 0.8             # beam 5 multiplies word errors by this
    context_gain: float = 0.9          # a previous-text prompt multiplies word errors by this
    heat: float = 0.12                 # extra word error per unit of temperature
    invent_per_s: dict = field(default_factory=lambda: {"silence": 0.01, "room": 0.02, "music": 0.05})
    confident: float = 0.6             # share of invented phrases with high probability
    loop_greedy: float = 0.03          # repetition loop per window, greedy
    loop_beam: float = 0.01
    loop_after_loop: float = 0.5       # added when the prompt itself is repetitive
    late_timestamp: float = 0.10       # share of last end timestamps that are up to 0.8 s late
    redraw: float = 0.10               # share of windows that differ between two runtimes (Lab C)
    lost_start: float = 0.03           # first utterance lost when the initial timestamp is free


@dataclass(frozen=True)
class Utterance:
    start: float
    end: float
    words: tuple[str, ...]
    vad_score: float                   # what a VAD would report, 0..1


@dataclass(frozen=True)
class Recording:
    seed: int
    duration: float
    utterances: tuple[Utterance, ...]
    noises: tuple[tuple[float, float, str, float], ...]   # start, end, kind, VAD score
    pieces: tuple[tuple[float, float, float], ...] = ()   # (new start, old start, length) after VAD

    def original(self, t: float) -> float:
        """Time in the file before VAD removed audio."""
        for new, old, length in self.pieces:
            if t < new + length:
                return old + max(0.0, t - new)
        return self.pieces[-1][1] + self.pieces[-1][2] if self.pieces else t


def make_recording(seed: int, minutes: float = 20.0, splice: bool = True) -> Recording:
    """Talk with pauses, isolated short replies, and (splice) 60 s room tone and 30 s music."""
    rng = np.random.default_rng(seed)
    utterances, noises, t = [], [], 0.5
    events = [("room", 60.0), ("music", 30.0)] if splice else []
    at = sorted(rng.uniform(0.2, 0.8, len(events)) * minutes * 60)
    while t < minutes * 60:
        if events and t > at[0]:
            kind, length = events.pop(0)
            at.pop(0)
            score = {"room": 0.15, "music": 0.45}[kind] + rng.normal(0, 0.08)
            noises.append((t, t + length, kind, float(score)))
            t += length + 0.3
            continue
        isolated = rng.random() < 0.12
        if isolated:                                        # long pause, short reply, long pause
            t += rng.uniform(4, 25)
        words = SHORT[rng.integers(len(SHORT))].split() if isolated else \
            [_COMMON[i] for i in rng.integers(0, len(_COMMON), rng.integers(5, 15))]
        end = t + 0.35 * len(words)
        score = rng.normal(0.62, 0.15) if isolated else rng.normal(0.9, 0.06)
        utterances.append(Utterance(t, end, tuple(words), float(np.clip(score, 0, 1))))
        t = end + (rng.uniform(4, 25) if isolated else rng.uniform(0.2, 1.2))
    return Recording(seed, t, tuple(utterances), tuple(noises))


def apply_vad(rec: Recording, onset: float, pad: float = 0.2) -> Recording:
    """Keep spans that score at least `onset`, cut the rest, and close the gaps."""
    spans = [(u.start, u.end, u) for u in rec.utterances if u.vad_score >= onset]
    spans += [(a, b, (k, s)) for a, b, k, s in rec.noises if s >= onset]
    t, utterances, noises, pieces = 0.0, [], [], []
    for a, b, item in sorted(spans, key=lambda x: x[0]):
        pieces.append((t, a - pad, b - a + 2 * pad))
        if isinstance(item, Utterance):
            utterances.append(replace(item, start=t + pad, end=t + pad + b - a))
        else:
            noises.append((t + pad, t + pad + b - a, *item))
        t += b - a + 2 * pad
    return Recording(rec.seed, t, tuple(utterances), tuple(noises), tuple(pieces))


@dataclass(frozen=True)
class Decoded:
    tokens: list[int]
    logprobs: list[float]
    no_speech: float


def _ts(seconds: float) -> int:
    return TIMESTAMP_BEGIN + int(np.clip(round(seconds / 0.02), 0, 1500))


def decode(rec: Recording, seek: int, prompt: list[int], temperature: float, beam: int = 1, *,
           timestamps: bool = True, initial_constraint: bool = True, assume: Assume = Assume(),
           jitter: int = 0, chunk: int = 0) -> Decoded:
    """Decode the 30 s window that starts at mel frame `seek`. The same call gives the same result.

    jitter stands for the numeric differences between runtimes (Lab C): a runtime with a
    nonzero jitter draws a share `redraw` of its windows differently from runtime 0.
    chunk tells batched chunks apart, because each starts at frame 0 of its own piece.
    """
    if jitter and np.random.default_rng([rec.seed, seek, chunk, jitter]).random() >= assume.redraw:
        jitter = 0
    rng = np.random.default_rng([rec.seed, seek, round(temperature * 10), beam, jitter, chunk])
    w0 = seek / 100
    w1 = min(w0 + 30.0, rec.duration)
    inside = [u for u in rec.utterances if u.end > w0 + 0.05 and u.start < w1 - 0.05]
    speech = sum(min(u.end, w1) - max(u.start, w0) for u in inside) / 30
    music = sum(max(0, min(b, w1) - max(a, w0)) for a, b, k, _ in rec.noises if k == "music") / 30
    nu = float(1 / (1 + math.exp(-(25 * (0.15 - speech - 0.12 * music) + rng.normal(0, 0.8)))))

    rich = [to_text([a]) for a in prompt[-60:]]
    looped_prompt = len(rich) >= 20 and len(set(rich)) <= len(rich) / 5
    p_loop = (assume.loop_beam if beam > 1 else assume.loop_greedy) + looped_prompt * assume.loop_after_loop
    if rng.random() < p_loop * math.exp(-3 * temperature):
        phrase = PHRASES[rng.integers(len(PHRASES))].split() * int(rng.integers(4, 41))
        level = 1.35 if speech < 0.02 else 0.35
        lp = [float(-level * v) for v in rng.uniform(0.8, 1.2, len(phrase))]
        return Decoded(([_ts(0)] if timestamps else []) + [WORD_ID[w] for w in phrase],
                       ([-0.2] if timestamps else []) + lp, nu)

    p_err = assume.word_error * (assume.beam_gain if beam > 1 else 1) * \
        (assume.context_gain if prompt and not looped_prompt else 1) + assume.heat * temperature
    items = []                                              # start, end, words, mean -logprob
    lose_first = rng.random() < assume.lost_start and not initial_constraint
    for u in inside[1 if lose_first else 0:]:
        step = (u.end - u.start) / len(u.words)
        said = [w for i, w in enumerate(u.words) if u.start + i * step >= w0 - 0.05 and u.start + (i + 1) * step <= w1 + 0.05]
        said = [VOCAB[rng.integers(len(VOCAB))] if rng.random() < p_err else w for w in said]
        if said:
            items.append((max(u.start, w0), u.end, said, 0.25 + 0.5 * temperature))
    edges = [w0] + [x for u in inside for x in (u.start, u.end)] + [w1]
    for a, b in zip(edges[::2], edges[1::2]):               # the gaps between speech
        if b - a < 2:
            continue
        kind = next((k for s, e, k, _ in rec.noises if s < (a + b) / 2 < e), "silence")
        if rng.random() < 1 - math.exp(-assume.invent_per_s[kind] * (b - a)):
            start = rng.uniform(a, b - 1.5)
            level = 0.3 if rng.random() < assume.confident else 1.9
            items.append((start, start + 1.2, PHRASES[rng.integers(len(PHRASES))].split(), level))
    items.sort(key=lambda x: x[0])

    tokens, lps = [], []
    last = -1.0
    for i, (a, b, words, level) in enumerate(items):
        unfinished = b > w1 + 0.05
        a, b = max(a - w0, last, 0.0), b - w0
        if i == len(items) - 2 and rng.random() < assume.late_timestamp:
            b += rng.uniform(0.1, 0.8)
        b = min(max(b, a + 0.02), 30.0)
        ids = [WORD_ID[w] for w in words]
        piece = [_ts(a), *ids] + ([] if unfinished else [_ts(b)]) if timestamps else ids
        tokens += piece
        lps += [float(-level * v) for v in rng.uniform(0.6, 1.4, len(piece))]
        last = b
        if unfinished:
            break
    return Decoded(tokens, lps, nu)
