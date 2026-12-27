"""Cloning evaluation that can be compared and falsified (Lesson 10.2). You write the TODOs.

SIM is a cosine similarity in [-1, 1]. WER is in percent and may exceed 100.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def cosine(a, b) -> float:
    """Cosine of the angle between two vectors; their lengths do not matter."""
    raise NotImplementedError("HINT: dot product over both lengths.")


def segment_similarity(x, reference, embed, segment: int, shortest: int) -> list[float]:
    """SIM of consecutive pieces of x, [frames, dim], against one reference embedding.

    Cut x into pieces of `segment` frames. A last piece with fewer than `shortest` frames is
    joined to the piece before it, because embeddings of very short pieces are unreliable.
    An x shorter than one segment is one piece.
    """
    raise NotImplementedError("HINT: list the cut points first, then decide about the last one.")


def edit_distance(text: list, heard: list) -> int:
    """Fewest substitutions, insertions and deletions that turn text into heard."""
    raise NotImplementedError("HINT: one row of the table per reference word.")


def corpus_wer(counts: list[tuple[int, int]]) -> float:
    """WER in percent of a corpus. counts holds (errors, reference words) per utterance."""
    raise NotImplementedError("HINT: long utterances have more words. Should they count more?")


@dataclass(frozen=True)
class Protocol:
    """Everything that must be equal before two SIM or WER numbers may be compared."""
    sv_model: str
    asr_model: str
    prompt: str             # length, source, condition and transcript of the prompts
    similarity_to: str      # which recording SIM is measured against
    test_set: str


@dataclass(frozen=True)
class Report:
    system: str
    protocol: Protocol
    sim: float
    wer: float
    truth_sim: float | None = None      # the ground-truth row, same protocol
    truth_wer: float | None = None


def normalise(r: Report) -> tuple[float, float]:
    """(rho_SIM, Delta_WER in points). Raise ValueError if the ground-truth row is missing."""
    raise NotImplementedError("HINT: a similarity is compared by ratio, an error rate by difference.")


def protocol_mismatch(a: Report, b: Report) -> list[str]:
    """Names of the Protocol fields that differ, in field order; empty means comparable."""
    raise NotImplementedError("HINT: compare field by field.")


def paired_interval(statistic, a: dict, b: dict, seed: int = 0, resamples: int = 1000) -> tuple[float, float, float]:
    """(point, low, high) of statistic(a) - statistic(b); 95% percentile bootstrap over speakers.

    a, b        {speaker: list of per-utterance values}, same speakers in both (else ValueError)
    statistic   takes one flat list of per-utterance values and returns a number
    Utterances of one speaker are not independent, and both arms use the same speakers. So
    draw speakers with replacement, and use the same draw for a and b.
    """
    raise NotImplementedError("HINT: what is the independent unit here, and what do both arms share?")
