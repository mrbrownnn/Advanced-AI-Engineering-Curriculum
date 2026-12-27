"""The attention decoding loop and its two exits (Lesson 8.2)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from toy import dropout, encode, gate_logit, location_score


@dataclass(frozen=True)
class Run:
    frames: int
    capped: bool
    alignment: np.ndarray


def attention_weights(query, memory, location, content_weight, location_weight):
    energy = content_weight * memory @ query + location_weight * location
    p = np.exp(energy - energy.max())
    return p / p.sum()


def gate_fires(logit, threshold):
    return 1 / (1 + np.exp(-logit)) > threshold


def decode(sentence, cfg, seed=0):
    rng = np.random.default_rng(seed)
    memory = encode(sentence.symbols)
    context, cumulative, rows, fired = memory[0], np.zeros(len(memory)), [], False
    while not fired and len(rows) < cfg.max_decoder_steps:
        a = attention_weights(dropout(context, cfg.dropout, rng), memory,
                              location_score(cumulative, sentence.durations),
                              cfg.content_weight, cfg.location_weight)
        cumulative = cumulative + a
        context = a @ memory
        rows.append(a)
        fired = gate_fires(gate_logit(cumulative, sentence.durations, rng), cfg.gate_threshold)
    return Run(len(rows), not fired, np.array(rows))
