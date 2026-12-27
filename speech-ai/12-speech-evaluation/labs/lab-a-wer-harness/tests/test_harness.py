"""Alignment, rates, empty references, and pairing."""
import random

import pytest

import corpus
from harness import Counts, align, mer, paired_interval, score, tokens, wer
from normalizers import Normalizer

RAW = Normalizer("raw", "1", lambda s: s)
LOWER = Normalizer("lower", "1", str.lower)
DROP_UM = Normalizer("drop-um", "1", lambda s: s.replace("um", ""))


def c(ref, hyp):
    return align(ref.split(), hyp.split())


def test_worked_examples():
    t = c("set a timer for ten minutes", "set the timer for ten minute please")
    assert t == Counts(4, 2, 0, 1), "HINT: a substitution costs 1, a deletion plus an insertion costs 2."
    assert wer(t) == 0.5 and mer(t) == pytest.approx(3 / 7), "HINT: MER adds I to the denominator."
    assert wer(c("yes", "yes yes yes")) == 2.0, "HINT: WER can exceed 1. Do not clip it."
    assert c("please call stella", "please call bella now") == Counts(2, 1, 0, 1), "HINT: read the alignment aloud."
    assert wer(c("it's 5 pm.", "it is five p m")) == pytest.approx(5 / 3), "HINT: divide by the reference length."


def test_counts_are_consistent_on_random_pairs():
    rng = random.Random(1)
    for _ in range(300):
        r, h = ([rng.choice("abc") for _ in range(rng.randrange(8))] for _ in range(2))
        k, back = align(r, h), align(h, r)
        assert k.hits + k.subs + k.dels == len(r), "HINT: every reference token is a hit, a substitution or a deletion."
        assert k.hits + k.subs + k.ins == len(h), "HINT: every hypothesis token is a hit, a substitution or an insertion."
        assert k.errors == back.errors, "HINT: the minimum cost is symmetric in its arguments."
        assert max(len(r), len(h)) >= k.errors >= abs(len(r) - len(h)), "HINT: this alignment is not the cheapest one."


def test_minimum_cost_is_found():
    assert align(list("kitten"), list("sitting")).errors == 3, "HINT: compare all three moves in each cell."
    assert align(list("abcdef"), list("bcdefa")).errors == 2, "HINT: shifting beats six substitutions."
    assert align(list("ab"), list("ba")).errors == 2


def test_undefined_rates_are_refused():
    for f, k in ((wer, Counts(ins=2)), (mer, Counts())):
        with pytest.raises(ValueError):
            f(k)
            pytest.fail("HINT: with N = 0 the insertion count is not a rate.")
    assert mer(Counts(ins=2)) == 1.0, "HINT: MER is still defined when only insertions exist."


def test_tokens():
    assert tokens(" a  b ") == ["a", "b"]
    assert tokens("a b", "char") == ["a", " ", "b"], "HINT: cer_default counts interior spaces."
    assert tokens("a b", "char", keep_spaces=False) == ["a", "b"], "HINT: the space rule is a declared choice."
    assert wer(align(tokens("a b", "char"), tokens("ab", "char"))) == pytest.approx(1 / 3)


def test_score_pools_counts():
    rep = score([("no thanks", "go thanks okay"), (" ".join("abcdefghijklmnopqr"),) * 2], RAW)
    assert wer(rep.total) == pytest.approx(0.1), "HINT: sum the counts over utterances, then divide once."
    assert (rep.normalizer, rep.version, rep.unit) == ("raw", "1", "word"), "HINT: the report names its normalizer."


def test_normalizer_reaches_both_sides():
    assert score([("Yes", "yes")], LOWER).total.errors == 0 and score([("yes", "Yes")], LOWER).total.errors == 0, \
        "HINT: apply the normalizer to the reference and to the hypothesis."


def test_empty_references_are_a_separate_slice():
    rep = score([("a b", "a b"), ("", "uh huh"), ("um", "um you"), ("", "")], DROP_UM)
    assert rep.total == Counts(hits=2), "HINT: insertions on a silent clip must not enter the pooled WER."
    assert rep.n_empty == 3, "HINT: the third reference has no token left after normalization."
    assert rep.empty_insertions == 3, "HINT: count the hypothesis tokens after normalization."
    assert len(rep.items) == 4 and rep.items[1] is None, "HINT: account for every input pair, in order."


def reports(b_errors, a_errors, n=10):
    def rep(errors):
        return score([(" ".join(["w"] * n), " ".join(["w"] * (n - e) + ["x"] * e)) for e in errors], RAW)
    return rep(a_errors), rep(b_errors)


def test_paired_interval_uses_the_pairing():
    base = [0, 1, 2, 3, 4, 5, 6, 7] * 10
    a, b = reports([e + 1 for e in base], base)
    assert paired_interval(a, b) == pytest.approx((0.1, 0.1, 0.1)), \
        "HINT: B makes exactly one more error on every utterance. Do both systems use the same indices?"


def test_interval_resamples_the_denominator_too():
    refs = [" ".join(["w"] * n) for n in (2, 4, 10, 30, 6, 20)]
    a = score([(r, r) for r in refs], RAW)
    b = score([(r, r.replace("w w", "w x")) for r in refs], RAW)
    assert paired_interval(a, b) == pytest.approx((0.5, 0.5, 0.5)), \
        "HINT: every utterance has the same rate, so every resample has it too. Which words did you divide by?"


def test_interval_matches_the_lesson_example():
    a, b = reports([1] * 8 + [0] * 92, [0] * 100)
    point, low, high = paired_interval(a, b, seed=0)
    assert point == pytest.approx(0.008), "HINT: the sign is B minus A."
    assert 0.002 <= low <= 0.004 and 0.012 <= high <= 0.015, \
        f"[{low}, {high}] HINT: Lesson 12.3 example 3 gives [0.003, 0.014] with 100 utterance resamples per replicate."


def test_interval_refuses_reports_that_do_not_match():
    a, _ = reports([0, 1], [0, 1])
    other = score([("w " * 10, "w " * 10)] * 2, LOWER)
    for b in (other, reports([0, 1, 1], [0, 1, 1])[1]):
        with pytest.raises(ValueError):
            paired_interval(a, b)
            pytest.fail("HINT: what must be equal before two systems can be paired?")


def test_corpus_is_seeded_and_references_are_shared():
    u = corpus.make_corpus(20, 0.5, 3)
    assert u == corpus.make_corpus(20, 0.5, 3)
    assert corpus.transcribe(u, "small", "written", 1) == corpus.transcribe(u, "small", "written", 1)
