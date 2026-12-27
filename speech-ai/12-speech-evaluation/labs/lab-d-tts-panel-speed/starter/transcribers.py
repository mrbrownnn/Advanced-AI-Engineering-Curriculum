"""Provided. Input texts and two SIMULATED ASR models that transcribe the TTS output.

No audio is used here. A word reaches the transcript in two steps: the TTS system says it wrong with
probability MISPRONOUNCE, and the ASR model then repairs, keeps, or adds errors.
"""
from __future__ import annotations

import numpy as np

MISPRONOUNCE = {"P": 0.06, "Q": 0.03}
# repair: chance that the ASR model guesses a mispronounced word from context
# own: its error rate on clean speech; per_noise: extra error rate per unit of noise in the audio
ASR = {"strong": {"repair": 0.7, "own": 0.01, "per_noise": 0.02, "digits": True},
       "weak": {"repair": 0.1, "own": 0.04, "per_noise": 0.20, "digits": False}}
DIGITS = {"two": "2", "five": "5", "seven": "7", "ten": "10", "twenty": "20"}
WORDS = ("please send the red box to our office near station and call me before lunch because "
         "we need new paper for a long meeting with some guests from another city").split()


def make_texts(n: int, seed: int = 0) -> list[str]:
    """Input texts with capital letters, punctuation, and a number in about 40% of them."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        w = list(rng.choice(WORDS, rng.integers(4, 16)))
        if rng.random() < 0.4:
            w.insert(int(rng.integers(len(w))), str(rng.choice(list(DIGITS))))
        text = " ".join(w)
        out.append(text[0].upper() + text[1:] + ".")
    return out


def transcribe(texts, system: str, asr: str, noise: float, seed: int) -> list[str]:
    """One transcript per text. `noise` is the noise in the synthesized audio (0 for system P)."""
    a, out = ASR[asr], []
    say, hear = np.random.default_rng((seed, ord(system))), np.random.default_rng((seed, ord(system), len(asr)))
    for text in texts:
        words = []
        for w in text.lower().rstrip(".").split():
            said_wrong = say.random() < MISPRONOUNCE[system]        # same audio for both ASR models
            wrong = (said_wrong and hear.random() >= a["repair"]) or hear.random() < a["own"] + a["per_noise"] * noise
            if wrong:
                w = str(hear.choice(WORDS)) if hear.random() < 0.8 else ""
            words.append(DIGITS.get(w, w) if a["digits"] else w)
        out.append(" ".join(w for w in words if w).capitalize() + ("." if a["digits"] else ""))
    return out
