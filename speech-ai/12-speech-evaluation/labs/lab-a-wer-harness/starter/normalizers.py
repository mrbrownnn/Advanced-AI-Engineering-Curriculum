"""Three text normalizers (Lesson 12.2): the hidden half of WER. You write the bodies.

Each takes one string and returns one string whose tokens are separated by single spaces,
with no space at the ends. Apply the same function to the reference and the hypothesis.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable

from tables import CONTRACTIONS, FILLERS, SPELLINGS, TITLES, numbers_to_digits, replace_all


@dataclass(frozen=True)
class Normalizer:
    """Name and version travel with the function: a number without them cannot be compared."""
    name: str
    version: str
    fn: Callable[[str], str]


def default_style(text: str) -> str:
    """Like jiwer's wer_default: collapse repeated spaces and strip the ends. Nothing else."""
    raise NotImplementedError("HINT: it does not lowercase.")


def standardize_style(text: str) -> str:
    """Like jiwer's wer_standardize: lowercase, expand CONTRACTIONS, delete [...] and <...>
    spans, collapse spaces. Punctuation stays."""
    raise NotImplementedError("HINT: does the order of lowercasing and expanding matter for \"Don't\"?")


def remove_symbols_and_diacritics(text: str, keep: str = "") -> str:
    """After NFKD decomposition: characters in `keep` stay; category Mn is deleted; every other
    character of category M*, S* or P* becomes one space; the rest stays."""
    raise NotImplementedError("HINT: unicodedata.category(c) returns two letters. Which rule comes first?")


def whisper_style(text: str) -> str:
    """The eight steps of Lesson 12.2, in that order, using the tables in tables.py.

    Step 6 keeps ".%$¢€£". Step 7 is numbers_to_digits, then SPELLINGS word by word. Step 8
    removes a currency or percent symbol that has no digit next to it, then collapses spaces.
    """
    raise NotImplementedError("HINT: write one line per step and print the text after each step.")


NORMALIZERS = [Normalizer("default", "lab-a-1", default_style),
               Normalizer("standardize", "lab-a-1", standardize_style),
               Normalizer("whisper_style", "lab-a-1", whisper_style)]
