"""Provided. A toy codec LM that reads words, and a toy recogniser. A SIMULATION, not a TTS model.

There are 12 words with 5 codes each: code // 5 is the word. EOS is an extra code. The model
keeps a position in the text, inferred only from the codes generated so far:
  - a code of the current word: stay;  a code of the next word: move on;
  - a code of an earlier word: the position jumps back to it (disordered alignment);
  - any other code: stay.
Next-code probabilities mix the current word and the next word. The wish to move on grows
with the time spent on the word, but never exceeds MAX_ADVANCE. On top of that comes
self-reinforcement of strength `copy`, an ASSUMPTION about codec LMs:
  - each occurrence of a code in the last 10 codes adds `copy` to its logit;
  - the code that followed the last earlier occurrence of the latest code gets 3 * copy.
With copy = 0 the model has no tendency to repeat. Any result about repetition is a result
about this assumption, so experiments sweep it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WORDS, PER_WORD = 12, 5
EOS = WORDS * PER_WORD
FRAMES_PER_WORD = 5.0
MAX_ADVANCE = 0.6
LEAK = 1e-3                 # probability spread over all other codes, and again for EOS
STEADY = (0, 1, 2)          # words that sound like a held vowel: one code dominates


def _word_codes(seed: int = 0) -> np.ndarray:
    """[WORDS, EOS + 1]: distribution over codes while saying each word."""
    rng = np.random.default_rng(seed)
    table = np.zeros((WORDS, EOS + 1))
    for w in range(WORDS):
        weights = np.array([0.88, 0.03, 0.03, 0.03, 0.03]) if w in STEADY else rng.dirichlet(np.full(PER_WORD, 3.0))
        table[w, w * PER_WORD:(w + 1) * PER_WORD] = weights
    return table


CODES = _word_codes()


@dataclass(frozen=True)
class Sentence:
    kind: str
    words: tuple[int, ...]
    text_tokens: int        # what the length guards see; a digit token is read as several words


def make_sentence(kind: str, seed: int) -> Sentence:
    """kind: normal, long, repetitive or numbers."""
    rng = np.random.default_rng((seed, len(kind)))
    if kind == "repetitive":        # a b c a b d a b e: legitimate repeats in the text itself
        a, b, *rest = rng.permutation(WORDS)[:5].tolist()
        words = [w for r in rest for w in (a, b, r)]
        return Sentence(kind, tuple(words), len(words))
    length = {"normal": 8, "long": 24, "numbers": 15}[kind]
    words = [int(rng.integers(WORDS))]
    while len(words) < length:
        w = int(rng.integers(WORDS))
        if w not in words[-3:]:
            words.append(w)
    return Sentence(kind, tuple(words), length // 5 if kind == "numbers" else length)


class Session:
    """One generation. probs() depends only on the sentence and the codes pushed so far."""

    def __init__(self, sentence: Sentence, copy: float):
        self.text, self.copy = sentence.words, copy
        self.pos = self.held = 0
        self.codes: list[int] = []

    def probs(self) -> np.ndarray:
        """Distribution over EOS + 1 codes for the next step."""
        advance = MAX_ADVANCE / (1 + np.exp(FRAMES_PER_WORD - 0.5 - self.held))
        p = (1 - advance) * CODES[self.text[self.pos]]
        if self.pos + 1 < len(self.text):
            p = p + advance * CODES[self.text[self.pos + 1]]
        else:
            p[EOS] += advance
        p[:EOS] += LEAK / EOS
        p[EOS] += LEAK
        if self.copy and self.codes:
            boost = np.zeros(EOS + 1)
            for c in self.codes[-10:]:
                boost[c] += self.copy
            for j in range(len(self.codes) - 2, -1, -1):
                if self.codes[j] == self.codes[-1]:
                    boost[self.codes[j + 1]] += 3 * self.copy
                    break
            p = p * np.exp(boost)
        return p / p.sum()

    def push(self, code: int) -> None:
        self.codes.append(code)
        word = code // PER_WORD
        if word != self.text[self.pos]:
            if self.pos + 1 < len(self.text) and word == self.text[self.pos + 1]:
                self.pos, self.held = self.pos + 1, 0
            elif word in self.text[:self.pos]:
                self.pos, self.held = max(j for j in range(self.pos) if self.text[j] == word), 0
        self.held += 1


def recognise(codes) -> list[int]:
    """Toy ASR: words heard in a code stream. Runs shorter than 2 codes are not heard."""
    runs: list[list[int]] = []
    for c in codes:
        w = c // PER_WORD
        if runs and runs[-1][0] == w:
            runs[-1][1] += 1
        else:
            runs.append([w, 1])
    heard = [w for w, n in runs if n >= 2]
    return [w for i, w in enumerate(heard) if i == 0 or heard[i - 1] != w]
