"""Cloning evaluation that can be compared and falsified (Lesson 10.2). You write the TODOs.

SIM is a cosine similarity in [-1, 1]. WER is in percent and may exceed 100.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def cosine(a, b) -> float:
    """Cosine of the angle between two vectors; their lengths do not matter."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def segment_similarity(x, reference, embed, segment: int, shortest: int) -> list[float]:
    """SIM of consecutive pieces of x, [frames, dim], against one reference embedding.

    Cut x into pieces of `segment` frames. A last piece with fewer than `shortest` frames is
    joined to the piece before it, because embeddings of very short pieces are unreliable.
    An x shorter than one segment is one piece.
    """
    cuts = list(range(0, len(x), segment)) + [len(x)]
    if len(cuts) > 2 and cuts[-1] - cuts[-2] < shortest:
        del cuts[-2]
    return [cosine(embed(x[a:b]), reference) for a, b in zip(cuts, cuts[1:])]


def edit_distance(text: list, heard: list) -> int:
    """Fewest substitutions, insertions and deletions that turn text into heard."""
    row = list(range(len(heard) + 1))
    for i, r in enumerate(text, 1):
        new = [i]
        for j, h in enumerate(heard, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (r != h)))
        row = new
    return row[-1]


def corpus_wer(counts: list[tuple[int, int]]) -> float:
    """WER in percent of a corpus. counts holds (errors, reference words) per utterance."""
    return 100 * sum(e for e, _ in counts) / sum(n for _, n in counts)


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
    if r.truth_sim is None or r.truth_wer is None:
        raise ValueError(f"{r.system}: no ground-truth row")
    return r.sim / r.truth_sim, r.wer - r.truth_wer


def protocol_mismatch(a: Report, b: Report) -> list[str]:
    """Names of the Protocol fields that differ, in field order; empty means comparable."""
    x, y = asdict(a.protocol), asdict(b.protocol)
    return [k for k in x if x[k] != y[k]]


def paired_interval(statistic, a: dict, b: dict, seed: int = 0, resamples: int = 1000) -> tuple[float, float, float]:
    """(point, low, high) of statistic(a) - statistic(b); 95% percentile bootstrap over speakers.

    a, b        {speaker: list of per-utterance values}, same speakers in both (else ValueError)
    statistic   takes one flat list of per-utterance values and returns a number
    Utterances of one speaker are not independent, and both arms use the same speakers. So
    draw speakers with replacement, and use the same draw for a and b.
    """
    if set(a) != set(b):
        raise ValueError("the two arms have different speakers")
    speakers, rng = sorted(a), np.random.default_rng(seed)

    def difference(chosen):
        return statistic([v for s in chosen for v in a[s]]) - statistic([v for s in chosen for v in b[s]])

    draws = [difference([speakers[i] for i in rng.integers(0, len(speakers), len(speakers))]) for _ in range(resamples)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(difference(speakers)), float(low), float(high)
