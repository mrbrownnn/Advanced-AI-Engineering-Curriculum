"""CHAIR in Python 3, after the logic of Lesson 10.1. You write the TODOs.

A mention is a pair (category, words): the category and the words of the caption that named it.
`synonyms` maps every surface form, one or two words, to its category.
"""
from __future__ import annotations

IRREGULAR = {"bus": "bus", "buses": "bus", "benches": "bench", "glass": "glass"}


def singular(word: str) -> str:
    """Given. A small stand-in for the singularizer of the reference script."""
    if word in IRREGULAR:
        return IRREGULAR[word]
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def read_synonyms(text: str) -> dict[str, str]:
    """{surface form: category} from lines like 'bicycle, bike'. The first entry of a line is its category."""
    raise NotImplementedError("HINT: the category itself is also a surface form.")


def caption_mentions(caption: str, synonyms: dict[str, str]) -> list[tuple[str, str]]:
    """Every mention in reading order, repeats included.

    Case does not matter. Words are compared whole and in the singular. A two-word name wins over
    the one-word names inside it and uses up both words. The two words must be in one sentence:
    punctuation between them breaks the name.
    """
    raise NotImplementedError("HINT: 'hot dog' is no dog. Which test comes first at each position?")


def ground_truth(annotation: dict, synonyms: dict[str, str], sources=("segments", "captions")) -> set[str]:
    """Categories in the image. annotation: {"segments": [category], "references": [caption]}.

    sources selects segments, reference captions, or both (their union).
    """
    raise NotImplementedError("HINT: a reference caption is a caption. You already have a parser.")


def chair(mentions: list[list[tuple[str, str]]], truths: list[set[str]], unique: bool = False) -> dict:
    """One list of mentions and one ground-truth set per caption.

    Keys: "chair_i", "chair_s", "mentions" (mean per caption), "n_mentions", "n_hallucinated", "n_captions".
    unique=True counts each category at most once per caption. chair_i is None when nothing was mentioned.
    ValueError when there are no captions or the lengths differ.
    """
    raise NotImplementedError("HINT: a caption without any mention still counts in one of the denominators.")


def flag_audit(mentions, truths) -> list[tuple[str, int, int]]:
    """(words, times flagged, times mentioned) per surface form with at least one flag, most flags first."""
    raise NotImplementedError("HINT: group by the words the caption used, not by the category.")


def match_mentions(a, b) -> tuple[list, list]:
    """Cut two caption sets to the same length, image by image.

    a[i] and b[i] describe the same image. Keep the first min(len(a[i]), len(b[i])) mentions of both.
    """
    raise NotImplementedError("HINT: after matching, the mean number of mentions must be equal.")
