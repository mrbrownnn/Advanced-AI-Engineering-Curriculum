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
    return " ".join(text.split())


def standardize_style(text: str) -> str:
    """Like jiwer's wer_standardize: lowercase, expand CONTRACTIONS, delete [...] and <...>
    spans, collapse spaces. Punctuation stays."""
    text = replace_all(text.lower(), CONTRACTIONS)
    return default_style(re.sub(r"[<\[][^>\]]*[>\]]", " ", text))


def remove_symbols_and_diacritics(text: str, keep: str = "") -> str:
    """After NFKD decomposition: characters in `keep` stay; category Mn is deleted; every other
    character of category M*, S* or P* becomes one space; the rest stays."""
    out = []
    for c in unicodedata.normalize("NFKD", text):
        cat = unicodedata.category(c)
        out.append(c if c in keep else "" if cat == "Mn" else " " if cat[0] in "MSP" else c)
    return "".join(out)


def whisper_style(text: str) -> str:
    """The eight steps of Lesson 12.2, in that order, using the tables in tables.py.

    Step 6 keeps ".%$¢€£". Step 7 is numbers_to_digits, then SPELLINGS word by word. Step 8
    removes a currency or percent symbol that has no digit next to it, then collapses spaces.
    """
    text = re.sub(r"[<\[][^>\]]*[>\]]", "", text.lower())
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(FILLERS, "", text)
    text = replace_all(text, CONTRACTIONS + TITLES)
    text = re.sub(r"(\d),(\d)", r"\1\2", text)
    text = re.sub(r"\.(?!\d)", " ", text)
    text = remove_symbols_and_diacritics(text, keep=".%$¢€£")
    text = " ".join(SPELLINGS.get(w, w) for w in numbers_to_digits(text).split())
    text = re.sub(r"[$¢€£](?!\d)", " ", text)
    text = re.sub(r"(?<!\d)%", " ", text)
    return default_style(text)


NORMALIZERS = [Normalizer("default", "lab-a-1", default_style),
               Normalizer("standardize", "lab-a-1", standardize_style),
               Normalizer("whisper_style", "lab-a-1", whisper_style)]
