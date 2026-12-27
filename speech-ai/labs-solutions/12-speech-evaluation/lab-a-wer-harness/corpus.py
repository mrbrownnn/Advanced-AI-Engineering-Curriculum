"""Provided. Synthetic transcripts and simulated recognisers. No audio, no real ASR model.

An utterance is a list of segments (spoken form, written form). The reference is the spoken
form. A "model size" is only a segment error rate. An output style decides how correct
segments are written:
    verbatim   the spoken form, lower case, no punctuation, fillers dropped
    written    the written form, with a capital letter and a full stop, fillers dropped
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZES = {"small": 0.12, "medium": 0.09, "large": 0.075}     # assumed error rate per segment
WORDS = ("the a we they you please call meet send bring train ticket office river garden market "
         "morning evening weather message doctor window kitchen music lesson paper number street "
         "after before under near with from about again never always quickly slowly open close "
         "start stop write read buy sell green yellow simple heavy early late").split()
FORMAT = [("it's", "It's"), ("we'll", "we'll"), ("don't", "don't"), ("five", "5"), ("ten", "10"),
          ("twenty dollars", "$20"), ("two thousand and five", "2005"), ("thirty", "30"),
          ("five p m", "5 PM"), ("o k", "OK"), ("um", ""), ("uh", ""), ("mr smith", "Mr. Smith"),
          ("favourite", "favorite")]
NO_SPEECH = "[noise]"                       # what an annotator writes on a clip without speech
HALLUCINATIONS = ["thank you for watching", "you", "please subscribe to the channel"]
HINDI = "दिन दान काम कम लड़का लड़की नमस्ते दुनिया पानी घर किताब समय".split()
HINDI_NEAR = {"दिन": "दान", "दान": "दिन", "काम": "कामी", "लड़का": "लड़की", "लड़की": "लड़का", "पानी": "पाना"}


@dataclass(frozen=True)
class Utterance:
    segments: tuple            # ((spoken, written), ...)
    difficulty: float          # multiplies every model's error rate: a hard clip is hard for all

    @property
    def reference(self) -> str:
        return " ".join(s for s, _ in self.segments)


def make_corpus(n: int, format_share: float, seed: int) -> list[Utterance]:
    """format_share: fraction of utterances that contain 2-4 numbers, contractions, fillers, ..."""
    rng = np.random.default_rng((seed, n))
    out = []
    for i in range(n):
        segs = [(w, w) for w in rng.choice(WORDS, rng.integers(5, 13))]
        if i < round(format_share * n):
            for k in rng.integers(len(FORMAT), size=rng.integers(2, 5)):
                segs.insert(int(rng.integers(len(segs) + 1)), FORMAT[k])
        out.append(Utterance(tuple(segs), float(rng.lognormal(-0.32, 0.8))))
    return out


def transcribe(corpus, size: str, style: str, seed: int) -> list[str]:
    """One simulated hypothesis per utterance."""
    rng = np.random.default_rng((seed, list(SIZES).index(size)))
    out = []
    for u in corpus:
        rate, words = min(0.9, SIZES[size] * u.difficulty), []
        for spoken, written in u.segments:
            good = "" if written == "" else (written if style == "written" else spoken)
            if rng.random() < rate:
                kind = rng.random()
                wrong = str(rng.choice(WORDS))
                good = wrong if kind < 0.6 else "" if kind < 0.85 else f"{good} {wrong}"
            words.append(good)
        text = " ".join(w for w in words if w)
        out.append(text[:1].upper() + text[1:] + "." if style == "written" and text else text)
    return out


def no_speech_pairs(n: int, rate: float, seed: int) -> list[tuple[str, str]]:
    """Clips without speech. With probability `rate` the model invents a phrase."""
    rng = np.random.default_rng(seed)
    return [(NO_SPEECH, str(rng.choice(HALLUCINATIONS)) if rng.random() < rate else "") for _ in range(n)]


def hindi_pairs(n: int, near_rate: float, seed: int) -> list[tuple[str, str]]:
    """Word lists, not sentences. An error replaces a word by one that differs in a vowel sign."""
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(n):
        ref = [str(w) for w in rng.choice(HINDI, 6)]
        pairs.append((" ".join(ref), " ".join(HINDI_NEAR.get(w, w) if rng.random() < near_rate else w for w in ref)))
    return pairs
