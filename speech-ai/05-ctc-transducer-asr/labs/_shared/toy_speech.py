"""Synthetic feature sequences for Labs B and E. Not part of any exercise.

There is no audio. Each letter has one fixed random feature vector. An utterance holds each
vector for the letter's duration, adds an onset cue and a word pause, smooths over time (so that
neighbours blend) and adds noise. Letter times are known exactly, so they can serve as references.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOP = 0.01                                        # seconds per feature frame
DIM = 16
CONSONANTS, VOWELS = "bdfgklmnprst", "aeiou"
LETTERS = CONSONANTS + VOWELS


def lexicon(n: int, seed: int = 0) -> list[str]:
    """n different invented words of 1-3 syllables; about a quarter contain a double consonant."""
    rng = np.random.default_rng(seed)
    out: list[str] = []
    while len(out) < n:
        w = ""
        for s in range(int(rng.integers(1, 4))):
            c = CONSONANTS[rng.integers(len(CONSONANTS))]
            w += (c * 2 if s and rng.random() < 0.25 else c) + VOWELS[rng.integers(5)]
        if w not in out:
            out.append(w)
    return out


@dataclass
class Utterance:
    words: list[str]
    feats: np.ndarray                              # (N, DIM), one row per HOP seconds
    duration: float                                # seconds
    rate: float                                    # letters and spaces per second
    word_times: list[tuple[float, float]]          # reference (start, end) of each word, seconds


class Voice:
    """One set of letter vectors."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.vec = {c: rng.normal(0, 1, DIM - 1) for c in LETTERS}

    def say(self, words, rate: float, rng, noise: float = 0.5, jitter: float = 0.35) -> Utterance:
        """`rate` counts letters and spaces per second. Durations vary around 1 / rate."""
        text = " " + " ".join(words) + " "
        dur = np.exp(rng.normal(0, jitter, len(text))) / rate
        edge = np.concatenate([[0], np.cumsum(dur)])
        n = int(round(edge[-1] / HOP))
        feats = np.zeros((n, DIM))
        times = (np.arange(n) + 0.5) * HOP
        which = np.searchsorted(edge, times, side="right") - 1
        for i, c in enumerate(text):
            if c == " ":
                continue
            on = which == i
            feats[on, 1:] = self.vec[c]
            feats[on, 0] = 2.0 * np.exp(-(times[on] - edge[i]) / 0.02)
        pad = np.pad(feats, ((2, 2), (0, 0)), mode="edge")
        feats = sum(pad[j:j + n] for j in range(5)) / 5
        feats += rng.normal(0, noise, feats.shape)
        spans, i = [], 1
        for w in words:
            spans.append((float(edge[i]), float(edge[i + len(w)])))
            i += len(w) + 1
        return Utterance(list(words), feats, float(edge[-1]), rate, spans)


class CharTokenizer:
    """Letters plus a space token. Ids start at 1; 0 is the blank."""

    def __init__(self):
        self.pieces = [" "] + list(LETTERS)

    def encode(self, words) -> list[int]:
        return [self.pieces.index(c) + 1 for c in " ".join(words)]

    def decode(self, ids) -> list[str]:
        return "".join(self.pieces[i - 1] for i in ids).split()


class BpeTokenizer:
    """Byte-pair-style merges learned from a word list. '|' marks a word start. Blank is 0."""

    def __init__(self, words, n_pieces: int):
        seqs = [tuple("|" + w) for w in words]
        self.pieces = sorted({c for s in seqs for c in s} | set(LETTERS) | {"|"})
        self.rank: dict[tuple[str, str], int] = {}
        while len(self.pieces) < n_pieces:
            count: dict[tuple[str, str], int] = {}
            for s in seqs:
                for p in zip(s, s[1:]):
                    count[p] = count.get(p, 0) + 1
            if not count:
                break                              # every word is already one piece
            best = max(count, key=lambda p: (count[p], p))
            self.rank[best] = len(self.rank)
            self.pieces.append(best[0] + best[1])
            seqs = [self._merge(s, best) for s in seqs]
        self.index = {p: i + 1 for i, p in enumerate(self.pieces)}
        self.cache: dict[str, list[int]] = {}

    @staticmethod
    def _merge(s, pair):
        out, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and (s[i], s[i + 1]) == pair:
                out.append(s[i] + s[i + 1])
                i += 2
            else:
                out.append(s[i])
                i += 1
        return tuple(out)

    def _word(self, w):
        s = tuple("|" + w)
        while len(s) > 1:
            pair = min(zip(s, s[1:]), key=lambda p: self.rank.get(p, 1 << 30))
            if pair not in self.rank:
                break
            s = self._merge(s, pair)
        return [self.index[p] for p in s]

    def encode(self, words) -> list[int]:
        out = []
        for w in words:
            if w not in self.cache:
                self.cache[w] = self._word(w)
            out += self.cache[w]
        return out

    def decode(self, ids) -> list[str]:
        return "".join(self.pieces[i - 1] for i in ids).replace("|", " ").split()
