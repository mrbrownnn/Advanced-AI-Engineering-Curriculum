"""Provided. Synthetic "speakers", a toy prompt-conditioned system, and toy SV / ASR models.

Nothing here is audio and nobody is imitated. A speaker is a set of random parameters. An
utterance is an array [frames, DIM] of made-up log energies at FPS frames per second.
Each word has a fixed length and adds up:
    average sound of the word + speaker offset + the speaker's own way to say this word
    + session offset (differs per recording) + frame noise
Channels act on energies: `noisy` adds a constant noise floor, `reverberant` smears in time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIM, WORDS, FPS, WORD_FRAMES = 12, 20, 50, 20       # one word lasts 0.4 s
SPEAKER_SD, OWN_SD, SESSION_SD, NOISE_SD, WORD_SD = 0.5, 0.3, 0.2, 0.8, 1.0
_rng = np.random.default_rng(123)
AVERAGE = _rng.normal(0, WORD_SD, (WORDS, DIM))     # average voice: one vector per word
FLOOR = 0.0                                         # log energy of the noise floor


@dataclass(frozen=True)
class Speaker:
    offset: np.ndarray      # [DIM]
    own: np.ndarray         # [WORDS, DIM]


def make_speaker(seed: int) -> Speaker:
    rng = np.random.default_rng((1, seed))
    return Speaker(rng.normal(0, SPEAKER_SD, DIM), rng.normal(0, OWN_SD, (WORDS, DIM)))


def random_words(n: int, rng) -> list[int]:
    """n words; the same word never occurs twice in a row."""
    words = [int(rng.integers(WORDS))]
    while len(words) < n:
        w = int(rng.integers(WORDS))
        if w != words[-1]:
            words.append(w)
    return words


def words_for(seconds: float) -> int:
    return int(np.ceil(seconds * FPS / WORD_FRAMES))


def record(speaker: Speaker, words: list[int], rng) -> np.ndarray:
    """A real recording of this synthetic speaker in a new session."""
    labels = np.repeat(words, WORD_FRAMES)
    x = AVERAGE[labels] + speaker.offset + speaker.own[labels] + rng.normal(0, SESSION_SD, DIM)
    return x + rng.normal(0, NOISE_SD, x.shape)


def channel(x: np.ndarray, condition: str) -> np.ndarray:
    """condition: clean, noisy or reverberant."""
    if condition == "noisy":
        return np.logaddexp(x, FLOOR)
    if condition == "reverberant":
        e = np.exp(x)
        for t in range(1, len(e)):
            e[t] = 0.35 * e[t] + 0.65 * e[t - 1]
        return np.log(e)
    return x


@dataclass(frozen=True)
class System:
    """Estimates a voice from the prompt, shrunk towards the average voice, then renders text.

    trust_voice, trust_word: frames of evidence at which an estimate gets half its weight.
    fade_s: the voice decays towards the average voice with this time constant.
    """
    trust_voice: float
    trust_word: float
    noise: float
    fade_s: float = float("inf")

    def speak(self, prompt: np.ndarray, transcript: list[int] | None, text: list[int], rng) -> np.ndarray:
        """transcript: words of the prompt as given by the user, or None. No weights change."""
        n = len(prompt)
        own = np.zeros((WORDS, DIM))
        if transcript is None:
            voice = (prompt.mean(0) - AVERAGE.mean(0)) * n / (n + self.trust_voice)
        else:
            labels = np.repeat(transcript, WORD_FRAMES)[:n]
            rest = prompt - AVERAGE[labels]
            voice = rest.mean(0) * n / (n + self.trust_voice)
            for w in set(labels.tolist()):
                mine = rest[labels == w] - rest.mean(0)
                own[w] = mine.sum(0) / (len(mine) + self.trust_word)
        labels = np.repeat(text, WORD_FRAMES)
        weight = np.exp(-np.arange(len(labels)) / FPS / self.fade_s)[:, None]
        x = AVERAGE[labels] + weight * (voice + own[labels])
        return x + rng.normal(0, self.noise, x.shape)


SYSTEMS = {
    "cautious": System(trust_voice=300, trust_word=400, noise=0.8),
    "eager": System(trust_voice=30, trust_word=20, noise=0.9),
    "eager, fading": System(trust_voice=30, trust_word=20, noise=0.8, fade_s=20),
}


def _training_set(seed: int, speakers: int = 60, sessions: int = 6):
    rng = np.random.default_rng((2, seed))
    for s in range(speakers):
        spk = make_speaker(10_000 + 1000 * seed + s)
        for _ in range(sessions):
            words = random_words(12, rng)
            yield s, words, record(spk, words, rng)


class SpeakerModel:
    """Toy speaker verification model: utterance statistics -> discriminant projection.

    stats "mean" pools means; "mean+std" also pools deviations. dims sets the embedding size.
    Two models give two scales of similarity for the same audio.
    """

    def __init__(self, name: str, stats: str, dims: int, seed: int):
        self.name, self.stats = name, stats
        ids, pooled = zip(*[(s, self._pool(x)) for s, _, x in _training_set(seed)])
        ids, pooled = np.array(ids), np.array(pooled)
        self.mean = pooled.mean(0)
        means = np.array([pooled[ids == s].mean(0) for s in np.unique(ids)])
        within = np.cov((pooled - means[ids]).T) + 1e-3 * np.eye(pooled.shape[1])
        whiten = np.linalg.inv(np.linalg.cholesky(within))
        _, vec = np.linalg.eigh(np.cov((means @ whiten.T).T))
        self.project = vec[:, ::-1][:, :dims].T @ whiten

    def _pool(self, x):
        return x.mean(0) if self.stats == "mean" else np.concatenate([x.mean(0), 3 * x.std(0)])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.project @ (self._pool(x) - self.mean)


class Recogniser:
    """Toy ASR: frame classifier trained on many speakers, smoothing, then runs of frames."""

    def __init__(self, seed: int = 0):
        frames, labels = [], []
        for _, words, x in _training_set(seed):
            frames.append(x)
            labels.append(np.repeat(words, WORD_FRAMES))
        frames, labels = np.concatenate(frames), np.concatenate(labels)
        self.means = np.array([frames[labels == w].mean(0) for w in range(WORDS)])
        self.inv = np.linalg.inv(np.cov((frames - self.means[labels]).T))

    def __call__(self, x: np.ndarray) -> list[int]:
        score = x @ self.inv @ self.means.T - 0.5 * np.einsum("ij,jk,ik->i", self.means, self.inv, self.means)
        total = np.vstack([np.zeros(WORDS), np.cumsum(score, 0)])
        t = np.arange(len(x))
        best = (total[np.minimum(t + 6, len(x))] - total[np.maximum(t - 5, 0)]).argmax(1)
        words, start = [], 0
        for i in range(1, len(best) + 1):
            if i == len(best) or best[i] != best[start]:
                if i - start >= 7 and (not words or words[-1] != best[start]):
                    words.append(int(best[start]))
                start = i
        return words
