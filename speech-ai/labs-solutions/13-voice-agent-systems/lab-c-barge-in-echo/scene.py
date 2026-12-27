"""Synthetic sounds, a room, and a scripted conversation. Provided: read it.

Voices are parameter sets (a pitch and a spectral tilt). Nothing here imitates a person.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RATE = 8000
FRAME_MS = 20
FRAME = RATE * FRAME_MS // 1000
WORD_LIKE = ("interrupt", "mm-hm")   # sounds that a recognizer turns into words


def tone_word(rng, ms: int, pitch: float, tilt: float, level: float = 0.1) -> np.ndarray:
    """One vowel-like word: harmonics of a gliding pitch, some breath noise, smooth edges."""
    n = ms * RATE // 1000
    t = np.arange(n) / RATE
    phase = 2 * np.pi * np.cumsum(pitch * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(2, 5) * t))) / RATE
    formant = rng.uniform(400, 1500)
    x = sum(k ** -tilt * np.exp(-((k * pitch - formant) / 900) ** 2) * np.sin(k * phase) for k in range(1, 25))
    x = x + 0.15 * np.std(x) * rng.normal(size=n)
    x *= np.minimum(1, np.minimum(np.arange(n), np.arange(n)[::-1]) / 80)
    return level * x / np.sqrt(np.mean(x ** 2))


@dataclass(frozen=True)
class Reply:
    audio: np.ndarray                # samples at RATE
    word_ends: tuple                 # ms from the start of the reply, one per word
    generation_ms: float             # how long the LLM stream needs to write it


def make_reply(rng, words: int = 14, lead_ms: int = 200) -> Reply:
    """Leading silence, then words of 160-380 ms with short gaps."""
    parts, ends, at = [np.zeros(lead_ms * RATE // 1000)], [], lead_ms
    for _ in range(words):
        ms, gap = 20 * int(rng.integers(8, 20)), 20 * int(rng.integers(0, 4))
        parts += [tone_word(rng, ms, 120, 0.5), np.zeros(gap * RATE // 1000)]
        ends.append(at + ms)
        at += ms + gap
    return Reply(np.concatenate(parts), tuple(ends), 0.8 * at)


def make_sound(rng, kind: str) -> np.ndarray:
    """A user-side sound: interrupt (1.2 s of speech), mm-hm, cough, or a door slam."""
    if kind == "interrupt":
        return np.concatenate([tone_word(rng, 400, 210, 0.8) for _ in range(3)])
    if kind == "mm-hm":
        return tone_word(rng, 360, 190, 1.5, 0.08)
    ms, decay = {"cough": (120, 80), "slam": (420, 250)}[kind]
    n = ms * RATE // 1000
    return 0.2 * rng.normal(size=n) * np.exp(-np.arange(n) / (decay * RATE / 1000))


@dataclass(frozen=True)
class Room:
    """Path from the loudspeaker to the microphone. gain is roughly echo level / agent level."""
    gain: float = 0.6
    delay_ms: float = 8.0

    def response(self) -> np.ndarray:
        rng, tail = np.random.default_rng(4), 160
        h = np.zeros(int(self.delay_ms * RATE / 1000) + tail)
        h[-tail:] = rng.normal(size=tail) * np.exp(-np.arange(tail) / 30)
        h[-tail] = 2.0
        return self.gain * h / np.sqrt(np.sum(h ** 2))


@dataclass(frozen=True)
class Step:
    """One agent reply and the sounds made during it: (kind, ms after the reply starts)."""
    reply: Reply
    sounds: tuple = ()
    label: str = "quiet"


SCRIPT = {
    "quiet": (),
    "interrupt": (("interrupt", 1500),),
    "early interrupt": (("interrupt", 200),),
    "mm-hm": (("mm-hm", 1600),),
    "cough": (("cough", 1400),),
    "slam": (("slam", 1200),),
    "slam then interrupt": (("slam", 800), ("interrupt", 4600)),
}


def make_script(rounds: int, seed: int) -> list[Step]:
    """Each round plays every entry of SCRIPT once, in the same order."""
    rng = np.random.default_rng(seed)
    return [Step(make_reply(rng), sounds, label) for _ in range(rounds) for label, sounds in SCRIPT.items()]


def is_speech(frame: np.ndarray) -> bool:
    """Energy VAD on one frame. It cannot tell a voice from a cough or an echo."""
    return float(np.sqrt(np.mean(frame ** 2))) > 0.02
