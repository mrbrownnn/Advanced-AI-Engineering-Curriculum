"""Crossed design and controlled prompt construction (Lesson 11.2).

Fill the functions that raise NotImplementedError. The reader and the task generator are provided in fixtures/.
"""
from __future__ import annotations

import itertools  # noqa: F401
import random  # noqa: F401

from toy_reader import line_tokens  # noqa: F401


def crossed(factors: dict[str, list]) -> list[dict]:
    """Every combination of the factor levels, as dicts, each exactly once."""
    raise NotImplementedError('HINT: a cell is one choice from every factor')


def is_crossed(cells: list[dict], a: str, b: str) -> bool:
    """True when every level of `a` that occurs in cells occurs with every level of `b`.

    A design that moves the evidence only when the length changes must return False.
    """
    raise NotImplementedError('HINT: compare the pairs you have with the pairs you would need')


def assemble(filler: list[str], evidence: list[str], distractors: list[str],
             length_tokens: int, position: float, seed: int) -> list[str]:
    """Build a prompt (a list of lines) with the evidence at a chosen depth.

    - Size: at most length_tokens, counted with line_tokens. Stop at the first filler line that
      does not fit, so the prompt is short by less than one filler line. Raise ValueError if the
      evidence and distractors alone do not fit, or if the filler list runs out first.
    - Filler lines are used in the given order, from the start of the list.
    - Every distractor is included, at places chosen with random.Random(seed).
    - Evidence lines stay together and in order. Position 0.0 puts them first, 1.0 puts them last.
      In between, insert them at the line boundary where the tokens before the evidence are
      closest to position * (tokens of all other lines).
    - Pairing: for the same filler, distractors, length and seed, removing the evidence must leave
      the same lines in the same order at every position. Only then does a comparison between
      positions change nothing but the position.
    """
    raise NotImplementedError('HINT: build the background first, without looking at the position; insert the evidence last')
