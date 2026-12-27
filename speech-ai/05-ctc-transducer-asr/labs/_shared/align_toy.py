"""Lab E plumbing: synthetic speech with known word times, and four trained CTC models.
Not part of any exercise.

Reference word times are exact because the generator placed the letters. Human references are not.
"""
from __future__ import annotations

import pathlib

import numpy as np
import torch

from ctc_model import TinyEncoder
from toy_speech import BpeTokenizer, Voice, lexicon

FIXTURE = pathlib.Path(__file__).resolve().parents[1] / "lab-e-word-timestamps" / "fixtures" / "aligners.npz"
# Subsampling and prior weight. A prior model is a copy of the plain one, trained on with label priors.
MODELS = {"plain 4x": (4, 0.0), "plain 8x": (8, 0.0), "prior 4x": (4, 0.3), "prior 8x": (8, 0.3)}
WORDS = lexicon(60, seed=4)
TOKENIZER = BpeTokenizer(WORDS, 120)
WORD_STARTS = {i + 1 for i, p in enumerate(TOKENIZER.pieces) if p.startswith("|")}      # ids that begin a word


def utterances(n: int, seed: int, noise: float = 0.5, low: int = 3, high: int = 8):
    """Sentences of invented words at 6-14 letters per second."""
    rng, voice, out = np.random.default_rng(seed), Voice(4), []
    for i in range(n):
        text = [WORDS[j] for j in rng.integers(0, len(WORDS), int(rng.integers(low, high)))]
        out.append(voice.say(text, float(rng.uniform(6, 14)), np.random.default_rng([seed, i]), noise=noise))
    return out


def new_model(name: str) -> TinyEncoder:
    return TinyEncoder(len(TOKENIZER.pieces) + 1, MODELS[name][0], d=48, attention=False)


def load(name: str) -> TinyEncoder:
    model = new_model(name)
    with np.load(FIXTURE) as f:
        model.load_state_dict({k: torch.from_numpy(f[f"{name}/{k}"].astype(np.float32)) for k in model.state_dict()})
    return model
