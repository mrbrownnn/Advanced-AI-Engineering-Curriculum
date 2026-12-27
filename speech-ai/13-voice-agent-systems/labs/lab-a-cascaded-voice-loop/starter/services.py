"""Synthetic callers and simulated ASR, LLM and TTS endpoints. Provided: read it.

All latencies come from `Profile`. They are assumptions, not measurements of any product.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from vclock import sleep_ms

RATE = 8000
WINDOW_MS = 10
_N = RATE * WINDOW_MS // 1000


@dataclass(frozen=True)
class Profile:
    asr_ms: float = 100.0            # finalization after the endpoint
    ttft_ms: float = 350.0           # LLM time to first token
    tokens_per_s: float = 40.0       # LLM decode rate
    ttfa_ms: float = 150.0           # TTS time to first audio when it streams
    synth_ms_per_token: float = 40.0  # extra wait per token when TTS does not stream
    audio_ms_per_token: float = 300.0
    network_ms: float = 40.0         # one way
    playout_ms: float = 60.0         # client buffer before the first sample
    sigma: float = 0.0               # lognormal spread of ASR, TTFT and TTFA
    load_sigma: float = 0.0          # a shared slowdown of one turn's TTFT and decode rate
    cold_ms: float = 0.0             # added to TTFT when the endpoint is cold
    cold_rate: float = 0.0           # fraction of turns that meet a cold endpoint


@dataclass(frozen=True)
class Turn:
    turn_id: int
    segments: tuple                  # alternating (is_speech, ms), starts with speech
    reply: tuple                     # reply tokens; punctuation is attached to the word before it

    @property
    def true_end_ms(self) -> float:
        """When the user really finished, counted from the start of the turn."""
        return sum(ms for _, ms in self.segments)


def make_turns(n: int, seed: int, first_sentence=(8, 16), mean_pauses: float = 1.0) -> list[Turn]:
    """Seeded callers. Pauses inside a turn are lognormal, median 300 ms, rounded to 10 ms."""
    rng = np.random.default_rng(seed)
    turns = []
    for i in range(n):
        segments = [(True, 10 * int(rng.integers(60, 160)))]
        for _ in range(rng.poisson(mean_pauses)):
            segments.append((False, max(30, 10 * round(float(rng.lognormal(np.log(30), 0.6))))))
            segments.append((True, 10 * int(rng.integers(40, 120))))
        length = int(rng.integers(first_sentence[0], first_sentence[1] + 1))
        comma = int(rng.integers(3, max(4, length - 3)))
        words = [f"w{k}" for k in range(length + int(rng.integers(6, 20)))]
        words[comma - 1] += ","
        words[length - 1] += "."
        words[-1] += "."
        turns.append(Turn(i, tuple(segments), tuple(words)))
    return turns


@lru_cache(maxsize=None)            # the same callers appear in many cells
def window_audio(turn: Turn, index: int) -> np.ndarray:
    """10 ms of synthetic microphone audio: a harmonic tone while speaking, low noise otherwise."""
    at, speaking = index * WINDOW_MS, False
    for is_speech, ms in turn.segments:
        if at < ms:
            speaking = is_speech
            break
        at -= ms
    noise = np.random.default_rng([turn.turn_id, index]).normal(0, 0.003, _N)
    if not speaking:
        return noise
    t = (np.arange(_N) + index * _N) / RATE
    return noise + 0.1 * np.sin(2 * np.pi * 140 * t) + 0.05 * np.sin(2 * np.pi * 560 * t)


def is_speech(audio: np.ndarray) -> bool:
    """Energy VAD for one window."""
    return float(np.sqrt(np.mean(audio ** 2))) > 0.02


class Services:
    """The remote side of one loop. `open_streams` counts LLM and TTS streams still running."""

    def __init__(self, profile: Profile, seed: int = 0):
        self.profile, self.seed, self.open_streams = profile, seed, 0

    def _draw(self, turn: Turn) -> dict:
        p, z = self.profile, np.random.default_rng([self.seed, turn.turn_id])
        asr, ttft, ttfa, load = z.normal(size=4)
        cold = z.random() < p.cold_rate
        slow = float(np.exp(p.load_sigma * load))
        return {"asr": p.asr_ms * float(np.exp(p.sigma * asr)),
                "ttft": p.ttft_ms * float(np.exp(p.sigma * ttft)) * slow + cold * p.cold_ms,
                "token": 1000.0 / p.tokens_per_s * slow,
                "ttfa": p.ttfa_ms * float(np.exp(p.sigma * ttfa))}

    async def mic(self, turn: Turn):
        """Yield (device_end_ms, audio) for each window, when it ARRIVES at the server.

        device_end_ms is the time at which the window ended at the microphone. The line stays
        open after the user stops, so this generator never ends by itself.
        """
        index = 0
        while True:
            await sleep_ms(WINDOW_MS if index else WINDOW_MS + self.profile.network_ms)
            yield (index + 1) * WINDOW_MS, window_audio(turn, index)
            index += 1

    async def asr_finalize(self, turn: Turn) -> None:
        await sleep_ms(self._draw(turn)["asr"])

    async def llm(self, turn: Turn):
        """Yield reply tokens. The first one comes after TTFT, the others at the decode rate."""
        d = self._draw(turn)
        self.open_streams += 1
        try:
            await sleep_ms(d["ttft"])
            for i, token in enumerate(turn.reply):
                if i:
                    await sleep_ms(d["token"])
                yield token
        finally:
            self.open_streams -= 1

    async def tts(self, turn: Turn, tokens: list, streaming: bool = True):
        """Yield pieces of audio (their length in ms) for one chunk of text."""
        self.open_streams += 1
        try:
            await sleep_ms(self._draw(turn)["ttfa"])
            if not streaming:
                await sleep_ms(self.profile.synth_ms_per_token * len(tokens))
            for _ in tokens:
                yield self.profile.audio_ms_per_token
        finally:
            self.open_streams -= 1

    async def downlink(self) -> None:
        await sleep_ms(self.profile.network_ms)

    async def playout_fill(self) -> None:
        await sleep_ms(self.profile.playout_ms)
