import json
import math
import pathlib

import pytest

from chair import caption_mentions, chair, flag_audit, ground_truth, match_mentions, read_synonyms

FIX = pathlib.Path(__file__).resolve().parents[1] / "fixtures"


def table():
    return read_synonyms((FIX / "synonyms.txt").read_text())


def synth(m, h):
    """Captions with m[i] mentions of which h[i] are not in the image."""
    ments = [[("dog", "dog")] * hi + [("cat", "cat")] * (mi - hi) for mi, hi in zip(m, h)]
    return ments, [{"cat"}] * len(m)


def test_read_synonyms():
    assert table()["bike"] == table()["bicycle"] == "bicycle" and table()["hot dog"] == "hot dog", \
        "HINT: the first entry names the category, and every entry maps to it."
    assert read_synonyms("a, b\n\n c , d ") == {"a": "a", "b": "a", "c": "c", "d": "c"}, "HINT: blank lines, spaces."


@pytest.mark.parametrize("text,want", json.loads((FIX / "parse_gold.json").read_text()))
def test_parser_matches_the_hand_labelled_sample(text, want):
    got = [c for c, _ in caption_mentions(text, table())]
    assert sorted(got) == sorted(want), f"{text!r}: got {got}. HINT: read the contract of caption_mentions again: " \
                                        "whole words, singular, two-word names first, sentence borders."


def test_mentions_keep_order_and_words():
    assert caption_mentions("A sofa, a dog and a mug.", table()) == [("couch", "sofa"), ("dog", "dog"), ("cup", "mug")], \
        "HINT: reading order matters for the length-matched comparison; the words matter for the audit."


def test_ground_truth_sources():
    ann = {"segments": ["dog"], "references": ["a puppy on a sofa.", "a lamp."]}
    assert ground_truth(ann, table()) == {"dog", "couch"}, "HINT: the paper insists on both sources (Lesson 10.1)."
    assert ground_truth(ann, table(), ("segments",)) == {"dog"}, "HINT: sources selects."
    assert ground_truth({"segments": ["dog"], "references": ["a mug"]}, table(), ("captions",)) == {"cup"}, "HINT: sources selects."


def test_lesson_numbers():
    r = chair(*synth([5, 3, 4, 0, 6, 2], [1, 0, 2, 0, 0, 1]))
    assert math.isclose(r["chair_i"], .20) and math.isclose(r["chair_s"], .50), \
        "HINT: guided practice (a) of Lesson 10.1. Which captions are in each denominator?"
    assert round(r["mentions"], 2) == 3.33 and (r["n_mentions"], r["n_hallucinated"], r["n_captions"]) == (20, 4, 6), \
        "HINT: the caption with no mention counts in the mean."


def test_repeats_and_unique():
    m = [caption_mentions("a dining table with a bowl, a fork and another fork", table())]
    t = [{"dining table", "bowl"}]
    assert math.isclose(chair(m, t)["chair_i"], .5), "HINT: every mention counts, repeats included."
    assert math.isclose(chair(m, t, unique=True)["chair_i"], 1 / 3), "HINT: unique counts a category once per caption."
    two = chair(m * 2, t * 2, unique=True)
    assert two["n_mentions"] == 6, "HINT: once per caption, not once per data set."


def test_nothing_mentioned():
    r = chair([[], []], [{"cat"}, set()])
    assert r["chair_i"] is None and r["chair_s"] == 0 and r["mentions"] == 0, \
        "HINT: no mention is no evidence. 0/0 is not 'no hallucination'."
    for bad in (([], []), ([[]], [])):
        with pytest.raises(ValueError):
            chair(*bad)


def test_audit_groups_by_words():
    m = [[("cup", "mug"), ("cup", "cup")], [("cup", "mug"), ("dog", "dog")], [("cup", "mug")]]
    got = flag_audit(m, [{"dog"}, {"dog"}, {"cup"}])
    assert [tuple(x) for x in got] == [("mug", 2, 3), ("cup", 1, 1)], \
        "HINT: a wrong synonym line shows up as one surface form with many flags. Count its unflagged mentions too."


def test_match_mentions():
    a, b = [[1, 2, 3], [4], []], [[7], [8, 9], [5]]
    x, y = match_mentions(a, b)
    assert (x, y) == ([[1], [4], []], [[7], [8], []]), "HINT: match image by image, and keep the FIRST mentions."
    assert a[0] == [1, 2, 3], "HINT: do not change the input."
