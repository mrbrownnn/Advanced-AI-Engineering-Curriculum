"""Provided. Word tables and a small number parser for whisper_style.

This is a teaching re-implementation. It matches the rows that Lesson 12.2 records from
the pinned EnglishTextNormalizer, and nothing more is claimed. Known gaps: percent signs,
ordinals, decimals in words, digit strings such as "five five", and most spellings.
"""
from __future__ import annotations

import re

CONTRACTIONS = [(r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\blet's\b", "let us"),
                (r"n't\b", " not"), (r"'re\b", " are"), (r"'s\b", " is"), (r"'d\b", " would"),
                (r"'ll\b", " will"), (r"'ve\b", " have"), (r"'m\b", " am")]
TITLES = [(r"\bmr\b", "mister"), (r"\bdr\b", "doctor")]
FILLERS = r"\b(hmm|mm|mhm|mmm|uh|um)\b"
SPELLINGS = {"colour": "color", "favourite": "favorite", "centre": "center"}

_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_ONES["o"] = 0
_TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALE = {"hundred": 100, "thousand": 1000}


def replace_all(text: str, table) -> str:
    for pattern, new in table:
        text = re.sub(pattern, new, text)
    return text


def numbers_to_digits(text: str) -> str:
    """'five' -> '5', 'two thousand and five' -> '2005', 'twenty dollars' -> '$20'."""
    words, out, i = text.split(), [], 0
    while i < len(words):
        total, group, last, j = 0, None, None, i
        while j < len(words):
            w = words[j]
            if w in _ONES and last in (None, "tens", "scale", "and") and not (last == "tens" and _ONES[w] > 9):
                group, last = (group or 0) + _ONES[w], "ones"
            elif w in _TENS and last in (None, "scale", "and"):
                group, last = (group or 0) + _TENS[w], "tens"
            elif w == "hundred" and group:
                group, last = group * 100, "scale"
            elif w == "thousand" and group:
                total, group, last = total + group * 1000, 0, "scale"
            elif w == "and" and last == "scale" and j + 1 < len(words) and (
                    words[j + 1] in _ONES or words[j + 1] in _TENS):
                last = "and"
            else:
                break
            j += 1
        if j > i:
            out.append(str(total + group))
            i = j
        else:
            out.append(words[i])
            i += 1
        if i < len(words) and words[i] in ("dollar", "dollars") and re.fullmatch(r"[\d.]+", out[-1]):
            out[-1] = "$" + out[-1]
            i += 1
    return " ".join(out)
