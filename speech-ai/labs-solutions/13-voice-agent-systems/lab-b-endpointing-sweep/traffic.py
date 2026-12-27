"""Synthetic callers as streams of VAD windows. Provided: read it.

A "caller" is a set of parameters. No recording and no real person is behind it. Each window
carries the two numbers that a VAD stage would produce: speech confidence and volume.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WINDOW_MS = 32
FEATURES = ("acoustic", "prosodic", "text")


@dataclass(frozen=True)
class Population:
    pause_median_ms: float = 320.0
    pause_sigma: float = 0.6
    pauses_per_turn: float = 1.5     # Poisson mean
    session_sigma: float = 0.0       # callers differ: one log shift of all pauses in a session
    dip_rate: float = 0.0            # chance that a speech window has low confidence
    burst_rate: float = 0.0          # chance per silent window that background speech starts
    burst_windows: int = 8           # how long such a burst lasts
    filler_rate: float = 0.0         # chance that a pause is followed by "um" and a second pause


POPULATIONS = {
    "typical": Population(),
    "hesitant": Population(pause_median_ms=420, pauses_per_turn=2.5, session_sigma=0.6),
    "telephony 8 kHz": Population(dip_rate=0.08),
    "filler-heavy": Population(filler_rate=0.5),
    "background TV": Population(burst_rate=0.02),
}
# Assumed distance, in noise standard deviations, between the cue at a real turn end and at a pause.
CUE_STRENGTH = {"acoustic": 0.8, "prosodic": 1.2, "text": 0.5}
SESSION = 10                         # turns per caller


@dataclass(frozen=True)
class CallerTurn:
    turn_id: int
    session: int
    spoken: tuple                    # true speech intervals (start_ms, end_ms), on the window grid
    windows: tuple                   # (confidence, volume) per window; long silence at the end
    cues: tuple                      # one row of FEATURES per silence onset; the last is the turn end

    @property
    def end_ms(self) -> float:
        return self.spoken[-1][1]


def make_traffic(population: Population, n: int, seed: int, cue_scale: float = 1.0,
                 tail_ms: int = 4000) -> list[CallerTurn]:
    """n turns, SESSION turns per caller. cue_scale 0 makes the cues carry no information."""
    rng, turns = np.random.default_rng(seed), []
    pull = cue_scale * np.array([CUE_STRENGTH[f] for f in FEATURES])
    for i in range(n):
        if i % SESSION == 0:
            shift = rng.normal(0, population.session_sigma)
        gaps = []
        for _ in range(rng.poisson(population.pauses_per_turn)):
            for _ in range(1 + (rng.random() < population.filler_rate)):
                gaps.append(population.pause_median_ms * np.exp(shift + rng.normal(0, population.pause_sigma)))
        at, spoken = 0, []
        for gap in [*gaps, None]:
            length = int(rng.integers(12, 45))
            spoken.append((at * WINDOW_MS, (at + length) * WINDOW_MS))
            at += length + (max(1, round(gap / WINDOW_MS)) if gap else 0)
        total = at + tail_ms // WINDOW_MS
        voiced = np.zeros(total, bool)
        for a, b in spoken:
            voiced[a // WINDOW_MS:b // WINDOW_MS] = True
        loud = voiced & (rng.random(total) >= population.dip_rate)
        for k in np.flatnonzero(~voiced & (rng.random(total) < population.burst_rate)):
            loud[k:k + population.burst_windows] |= ~voiced[k:k + population.burst_windows]
        confidence = np.where(loud, rng.uniform(0.75, 1.0, total), rng.uniform(0.0, 0.55, total))
        volume = np.where(voiced | loud, rng.uniform(0.65, 0.9, total), rng.uniform(0.1, 0.4, total))
        final = np.arange(len(spoken)) == len(spoken) - 1
        cues = rng.normal(size=(len(spoken), 3)) + np.where(final[:, None], pull / 2, -pull / 2)
        turns.append(CallerTurn(i, i // SESSION, tuple(spoken), tuple(zip(confidence.tolist(), volume.tolist())),
                                tuple(map(tuple, cues.tolist()))))
    return turns
