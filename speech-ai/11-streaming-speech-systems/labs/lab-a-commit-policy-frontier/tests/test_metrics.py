import pytest

from metrics import align, commit_latencies, revisions, wer
from toy_recognizer import Word


def test_wer_counts_all_three_error_kinds():
    ref = "a b c d".split()
    for text, errors in [("a b c d", 0), ("a x c d", 1), ("a c d", 1), ("a b b c d", 1), ("", 4), ("x a c", 3)]:
        assert wer(ref, text.split()) == pytest.approx(errors / 4), \
            f"{text!r}. HINT: minimum edits, divided by the REFERENCE length."


def test_alignment_covers_both_sides_in_order():
    pairs = align("a b c d".split(), "a c d e".split())
    assert [i for i, _ in pairs if i is not None] == [0, 1, 2, 3], "HINT: every reference word appears once."
    assert [j for _, j in pairs if j is not None] == [0, 1, 2, 3], "HINT: every hypothesis word appears once."
    assert (2, 1) in pairs and (3, 2) in pairs, "HINT: a deletion must shift the later matches."


def test_revisions():
    shown = [s.split() for s in ("the cat", "the cap sat", "the cap sat on")]
    assert revisions(shown) == 1, "HINT: added words are not revisions; the changed word is one."
    assert revisions([["a", "b", "c"], ["a"]]) == 2, "HINT: a word that disappears was also revised."
    assert revisions([["a"], ["b"], ["a"]]) == 2, "HINT: compare neighbours, not first against last."


def test_latency_is_measured_from_the_true_word_end():
    speech = [Word(0.0, 0.4, "a"), Word(0.5, 0.9, "b"), Word(1.0, 1.4, "c")]
    commits = [(Word(0.1, 0.7, "a"), 1.3), (Word(1.0, 1.9, "c"), 2.4)]
    assert commit_latencies(speech, commits) == pytest.approx([0.9, 1.0]), \
        "HINT: align texts first, then use the end time in `speech`."
    wrong = [(Word(0.1, 0.7, "x"), 1.3)]
    assert commit_latencies(speech[:1], wrong) == [], "HINT: a wrong word has no commit time to report."
