"""Scripted callers and assumed service times. Provided: read it. Times are ms."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CITIES = ("Rome", "Milan", "Turin", "Naples", "Genoa")


@dataclass(frozen=True)
class Times:
    """The budget of Lesson 13.5, plus the detectors. All values are assumptions."""
    eager: float = 200               # silence before a provisional end of turn
    confirm: float = 800             # silence before the confirmed end of turn
    notice: float = 200              # speech before the VAD reports that the user is back
    asr: float = 100
    first_pass: float = 350          # LLM until the tool-call arguments, or the first token
    tool: float = 400
    effect_at: float = 0.5           # when the booking becomes real, as a fraction of `tool`
    tool_fails_once: bool = False    # the first try fails without an effect and is repeated
    second_pass: float = 300
    chunk: float = 100
    ttfa: float = 150
    network: float = 80
    playout: float = 60


@dataclass(frozen=True)
class Utterance:
    """speech: intervals (start, end, city or None). eager: does the detector guess "done" after each?"""
    uid: int
    category: str
    speech: tuple
    eager: tuple
    needs_tool: bool = True

    @property
    def end(self) -> float:
        return self.speech[-1][1]

    @property
    def wanted(self) -> str | None:
        """The city that the user finally wants."""
        return [c for *_, c in self.speech if c][-1] if self.needs_tool else None


CATEGORIES = ("clean", "question", "pause", "false start", "self-correction", "late correction")


def make_script(n_each: int, seed: int) -> list[Utterance]:
    """n_each utterances per category.

    Pauses inside an utterance are lognormal with median 350 ms. A late correction comes 600 to
    2,500 ms after the user seemed to be done.
    """
    rng, out = np.random.default_rng(seed), []
    for category in CATEGORIES:
        for _ in range(n_each):
            a, b = (str(c) for c in rng.choice(CITIES, 2, replace=False))
            gap = float(rng.lognormal(np.log(350), 0.5))
            if category == "late correction":
                gap = float(rng.uniform(600, 2500))
            values = {"clean": (a,), "question": (None,), "pause": (a, None), "false start": (None, a),
                      "self-correction": (a, b), "late correction": (a, b)}[category]
            speech, at = [], 0.0
            for i, city in enumerate(values):
                at += gap if i else 0.0
                length = float(rng.uniform(600, 1500))
                speech.append((at, at + length, city))
                at += length
            guesses = tuple(bool(rng.random() < (0.9 if i == len(values) - 1 else 0.6)) for i in range(len(values)))
            out.append(Utterance(len(out), category, tuple(speech), guesses, category != "question"))
    return out
