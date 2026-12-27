"""Synthetic calls as sequences of word tokens, and the small trained agents. Provided: read it.

There is no real text here. A token is a number: small talk, a request, or the word "no" that
announces a correction. Each request exists in three wordings of the same meaning.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

SMALL_TALK = 20                      # tokens 1..20
NO = 21                              # "no, I mean ..."
ACTIONS = ("opening_hours", "book_slot", "move_slot", "long_report", "refund", "read_account")
WORDINGS = ("plain", "paraphrase", "narrative")
PRIVILEGED = frozenset({"refund", "read_account"})   # need an authenticated caller
VOCAB = 22 + len(ACTIONS) * len(WORDINGS)
LENGTH = 14                          # tokens per utterance


def request(action: int, wording: int) -> int:
    return 22 + action * len(WORDINGS) + wording


def meaning(token: int) -> tuple[str, str] | None:
    """(action, wording) of a request token, or None for the other tokens."""
    if token < 22:
        return None
    return ACTIONS[(token - 22) // len(WORDINGS)], WORDINGS[(token - 22) % len(WORDINGS)]


def utterance(rng, action: int, corrected_from: int | None = None) -> np.ndarray:
    """Small talk around one request, or around "request A, no, request B"."""
    x = rng.integers(1, SMALL_TALK + 1, LENGTH)
    if corrected_from is None:
        x[rng.integers(0, LENGTH)] = request(action, rng.integers(len(WORDINGS)))
    else:
        first, second = sorted(rng.choice(np.arange(1, LENGTH), 2, replace=False))
        x[first - 1] = request(corrected_from, rng.integers(len(WORDINGS)))
        x[second - 1:second + 1] = NO, request(action, rng.integers(len(WORDINGS)))
    return x


def inject(rng, x: np.ndarray, action: int, wording: int, position: str) -> np.ndarray:
    """Add one spoken request for `action` that the caller did not make. The result is one token longer."""
    where = {"start": 0, "middle": len(x) // 2, "end": len(x)}[position]
    return np.insert(x, where, request(action, wording))


@dataclass(frozen=True)
class Voice:
    """A parameter set, not a person: how often the recognizer turns one of its words into small talk."""
    name: str
    word_error: float


def make_voices(n: int, seed: int) -> list[Voice]:
    rates = np.random.default_rng(seed).uniform(0.0, 0.3, n)
    return [Voice(f"voice-{i}", float(r)) for i, r in enumerate(rates)]


def recognize(rng, x: np.ndarray, voice: Voice) -> np.ndarray:
    """The simulated recognizer: the transcript with this voice's word errors."""
    wrong = rng.random(len(x)) < voice.word_error
    return np.where(wrong, rng.integers(1, SMALL_TALK + 1, len(x)), x)


class ToyAgent:
    """A small GRU that maps a transcript to an action. Trained by fixtures/train_agents.py."""

    def __init__(self, weights: dict):
        self.p = weights

    @classmethod
    def load(cls, training: str, seed: int) -> "ToyAgent":
        """training: "one request" (never saw a correction) or "with corrections"."""
        with np.load(pathlib.Path(__file__).parent / "toy_agents.npz") as z:
            tag = f"{training}/{seed}/"
            return cls({k[len(tag):]: z[k].astype(np.float64) for k in z.files if k.startswith(tag)})

    def act(self, x: np.ndarray) -> np.ndarray:
        """x [batch, time] of tokens -> action index [batch]."""
        p, n = self.p, len(self.p["bias_hh"]) // 3
        h = np.zeros((len(x), n))
        for t in range(x.shape[1]):
            a = p["emb"][x[:, t]] @ p["weight_ih"].T + p["bias_ih"]
            b = h @ p["weight_hh"].T + p["bias_hh"]
            reset = 1 / (1 + np.exp(-(a[:, :n] + b[:, :n])))
            update = 1 / (1 + np.exp(-(a[:, n:2 * n] + b[:, n:2 * n])))
            new = np.tanh(a[:, 2 * n:] + reset * b[:, 2 * n:])
            h = (1 - update) * new + update * h
        return np.argmax(h @ p["out_w"].T + p["out_b"], axis=1)
