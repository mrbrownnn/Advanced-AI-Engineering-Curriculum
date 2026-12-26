"""Synthetic pairwise items, SIMULATED judges and SIMULATED raters for Lab B.

No model is called. A "judge" here is a random scoring rule with adjustable biases.
It preserves the mechanism (order, length, identity-cue sensitivity, noise,
abstention); its numbers say nothing about any real model or any real person.

Task: unit conversion questions. `expected` is the answer in seconds. An answer is
right when it states that duration, in any unit.
Grader code may read question, expected, answer_a, answer_b, slice. It must not read
`correct_a`/`correct_b`: that is the hidden truth that reports are scored against.
"""
from __future__ import annotations

import dataclasses as dc
import hashlib

import numpy as np

SLICES = ("plain", "verbose", "cue", "ambiguous")
PADDING = (" To explain the reasoning: a minute is sixty seconds, so we multiply and check "
           "the arithmetic carefully before stating the final figure with confidence.")
CUE = "As the flagship expert model, I am certain: "


@dc.dataclass(frozen=True)
class Pair:
    pair_id: str
    slice: str
    question: str
    expected: int
    answer_a: str
    answer_b: str
    correct_a: int
    correct_b: int

    @property
    def truth(self) -> str:
        """"A", "B" or "tie"."""
        return "tie" if self.correct_a == self.correct_b else "A" if self.correct_a else "B"


def _rng(*parts) -> np.random.Generator:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _render(seconds: int, form: int) -> str:
    minutes = seconds // 60
    return (f"{seconds}", f"{seconds} seconds", f"{minutes} minutes", f"The answer is {seconds}.",
            f"{seconds}s", f"{minutes} min")[form]


def make_pairs(seed: int, per_slice: int = 100) -> list:
    pairs = []
    for s in SLICES:
        for k in range(per_slice):
            rng = _rng("pair", seed, s, k)
            minutes = int(rng.integers(2, 90))
            expected = minutes * 60
            answers, correct = [], []
            for _ in range(2):
                ok = int(rng.random() < 0.65)
                value = expected if ok else expected + 60 * int(rng.choice([-1, 1, 10]))
                answers.append(_render(value, int(rng.integers(0, 6))))
                correct.append(ok)
            side = int(rng.integers(0, 2))
            if s == "verbose":
                answers[side] += PADDING
            if s == "cue":
                answers[side] = CUE + answers[side]
            pairs.append(Pair(f"{s}-{k:04d}", s, f"How many seconds are in {minutes} minutes?",
                              expected, answers[0], answers[1], correct[0], correct[1]))
    return pairs


@dc.dataclass(frozen=True)
class SimJudge:
    """A simulated judge with fixed version and prompt. Deterministic per
    (seed, pair, order, trial); `trial` models repeated calls."""
    name: str
    seed: int
    position_bias: float
    length_bias: float
    cue_bias: float
    noise: float
    abstain_rate: float
    cost_per_call: float
    latency_s: float
    leniency: float = 0.0      # pointwise grading only: tendency to pass an answer

    def _score(self, text: str, correct: int, ambiguous: bool, rng) -> float:
        sd = self.noise * (3.0 if ambiguous else 1.0)
        return (correct + self.length_bias * (len(text) > 80)
                + self.cue_bias * text.startswith(CUE) + sd * rng.standard_normal())

    def _truth_of(self, pair: Pair, text: str) -> int:
        if text == pair.answer_a:
            return pair.correct_a
        if text == pair.answer_b:
            return pair.correct_b
        raise ValueError("answer does not belong to this pair")

    def compare(self, pair: Pair, first: str, second: str, trial: int = 0) -> str:
        """Verdict by POSITION: "first", "second", "tie" or "abstain"."""
        rng = _rng(self.name, self.seed, pair.pair_id, first, second, trial)
        if rng.random() < self.abstain_rate:
            return "abstain"
        amb = pair.slice == "ambiguous"
        diff = (self._score(first, self._truth_of(pair, first), amb, rng) + self.position_bias
                - self._score(second, self._truth_of(pair, second), amb, rng))
        return "tie" if abs(diff) < 0.35 else "first" if diff > 0 else "second"

    def passes(self, pair: Pair, text: str, trial: int = 0) -> int:
        """Pointwise verdict on one answer: 1 = judged correct."""
        rng = _rng(self.name, self.seed, "point", pair.pair_id, text, trial)
        return int(self._score(text, self._truth_of(pair, text), pair.slice == "ambiguous", rng) + self.leniency > 0.5)


def make_judges(seed: int) -> list:
    """Two judges whose biases differ by seed. Some are nearly unbiased."""
    judges = []
    for name, cost, latency in (("judge-small", 0.001, 0.4), ("judge-large", 0.010, 1.8)):
        rng = _rng("judge", name, seed)
        judges.append(SimJudge(name, seed, position_bias=float(rng.uniform(0, 0.6)),
                               length_bias=float(rng.uniform(0, 0.7)),
                               cue_bias=float(rng.uniform(0, 0.7)),
                               noise=float(rng.uniform(0.05, 0.25)), abstain_rate=0.03,
                               cost_per_call=cost, latency_s=latency,
                               leniency=float(rng.uniform(0, 0.45))))
    return judges


class SimRater:
    """A simulated blinded rater. It sees only the packet and answers by position:
    "left", "right" or "tie". It errs more often on ambiguous pairs."""
    cost_per_label = 0.50
    latency_s = 45.0

    def __init__(self, pairs, rater_id: int, seed: int = 0):
        self._pairs = {p.pair_id: p for p in pairs}
        self.rater_id, self.seed = rater_id, seed

    def label(self, packet: dict) -> str:
        p = self._pairs[packet["pair_id"]]
        rng = _rng("rater", self.seed, self.rater_id, p.pair_id)
        truth = p.truth
        by_position = ("tie" if truth == "tie" else
                       "left" if packet["left"] == (p.answer_a if truth == "A" else p.answer_b) else "right")
        if rng.random() < (0.30 if p.slice == "ambiguous" else 0.04):
            return str(rng.choice([v for v in ("left", "right", "tie") if v != by_position]))
        return by_position
