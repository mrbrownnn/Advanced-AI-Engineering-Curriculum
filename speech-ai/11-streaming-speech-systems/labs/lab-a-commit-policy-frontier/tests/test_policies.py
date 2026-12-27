"""Commit rules on hand-made hypotheses."""
import pytest

from commit_policies import AlignAtt, LocalAgreement2, commit_interval, drop_committed
from stream import run_stream
from toy_recognizer import Hypothesis, ToyRecognizer, Word, make_speech


def hyp(text, start=0.0, step=0.5, mid=False):
    ws = [Word(start + i * step, start + (i + 1) * step - 0.02, t, start + (i + 0.6) * step)
          for i, t in enumerate(text.split())]
    return Hypothesis(tuple(ws), mid)


def texts(words):
    return " ".join(w.text for w in words)


def test_commit_interval_worked_examples():
    h = "HINT: Lesson 11.1: which terms does the word pay even when it ends on a boundary?"
    assert commit_interval(1.0, 0.0, 2, 0.30, 0.05) == pytest.approx((1.35, 1.85, 2.35)), h
    assert commit_interval(0.64, 0.32, 1, 0.30, 0.05) == pytest.approx((0.67, 0.99, 1.31)), h


def test_local_agreement_worked_example():
    p = LocalAgreement2()
    new, tail = p.update(hyp("the cat"), 1.0)
    assert new == [] and texts(tail) == "the cat", "HINT: one hypothesis agrees with nothing yet, but it is shown."
    new, tail = p.update(hyp("the cap sat"), 2.0)
    assert (texts(new), texts(tail)) == ("the", "cap sat"), "HINT: longest common PREFIX of the last two."
    new, tail = p.update(hyp("the cap sat on"), 3.0)
    assert (texts(new), texts(tail)) == ("cap sat", "on"), "HINT: committed words leave both sides of the comparison."


def test_agreement_stops_at_the_first_mismatch():
    p = LocalAgreement2()
    p.update(hyp("a b c d"), 1.0)
    assert texts(p.update(hyp("a x c d"), 2.0)[0]) == "a", "HINT: a later match does not repair an earlier mismatch."
    assert texts(p.update(hyp("a b c d"), 3.0)[0]) == "", "HINT: compare with the LAST hypothesis, not an older one."


def test_drop_committed_uses_time_then_text():
    done = list(hyp("a b c").words)                    # c ends at 1.48
    assert texts(drop_committed(hyp("a b c d").words, done)) == "d", "HINT: filter on the start time."
    late = [Word(1.40, 1.55, "c"), Word(1.6, 1.9, "d")]
    assert texts(drop_committed(late, done)) == "d", "HINT: noise moved 'c' past the time filter."
    pair = [Word(1.40, 1.42, "b"), Word(1.43, 1.55, "c"), Word(1.6, 1.9, "d")]
    assert texts(drop_committed(pair, done)) == "d", "HINT: try sizes above 1 at the seam."
    far = [Word(4.0, 4.3, "c")]
    assert texts(drop_committed(far, done)) == "c", "HINT: a word said again much later is a new word."
    early = [Word(0.5, 0.98, "zz"), Word(1.39, 1.7, "y")]
    assert texts(drop_committed(early, done)) == "y", "HINT: the guard is 0.1 s before the last committed end."
    assert texts(drop_committed(late, [])) == "c d"


def test_alignatt_threshold_and_order():
    # Attention peaks at 0.3, 0.8, 1.3, 1.8 s.
    assert texts(AlignAtt(25).update(hyp("a b c d"), 2.0)[0]) == "a b c", "HINT: 25 frames are 0.5 s."
    assert texts(AlignAtt(50).update(hyp("a b c d"), 2.0)[0]) == "a b", "HINT: one frame is FRAME_S seconds."
    back = Hypothesis((Word(0, .4, "a", .3), Word(.5, .9, "b", 1.9), Word(1, 1.4, "c", 1.2)), False)
    assert texts(AlignAtt(25).update(back, 2.0)[0]) == "a", "HINT: decoding STOPS there; later words are not reached."


def test_truncation_handling_is_per_update():
    h = hyp("a b cu-", mid=True)
    assert texts(AlignAtt(0, False).update(h, 1.5)[0]) == "a b cu-", "HINT: with handling off nothing is dropped."
    p = AlignAtt(0, True)
    assert texts(p.update(h, 1.5)[0]) == "a b", "HINT: the last word is cut, so leave it for the next update."
    assert texts(p.update(hyp("a b cut"), 2.0)[0]) == "cut", "HINT: a dropped word must come back."


def test_finish_commits_the_rest():
    for p in (LocalAgreement2(), AlignAtt(50)):
        first = p.update(hyp("a b c"), 1.5)[0]
        rest = p.finish(hyp("a b c"), 1.5)
        assert texts(first + rest) == "a b c", "HINT: nothing lost, nothing twice."
        assert p.finish(hyp("a b c"), 1.5) == []


@pytest.mark.parametrize("make", [LocalAgreement2, lambda: AlignAtt(25)])
def test_stream_recovers_the_transcript_of_an_ideal_recogniser(make):
    rec = ToyRecognizer(make_speech(3, 60.0, repeat_share=0.0), 3, settle_s=0.0, offline_error=0.0, time_noise_s=0.0)
    run = run_stream(rec, make(), 1.0, trim_s=10.0)
    assert run.texts == [w.text for w in rec.speech], \
        "HINT: with perfect hypotheses only the seam logic can lose or repeat a word."


def test_mean_latency_follows_the_formula_when_nothing_is_unstable():
    from metrics import commit_latencies
    lat = []
    for seed in range(4):
        rec = ToyRecognizer(make_speech(seed, 120.0, repeat_share=0.0), seed, settle_s=0.0, offline_error=0.0, time_noise_s=0.0)
        run = run_stream(rec, LocalAgreement2(), 1.0)
        tc = sum(u["tc"] for u in run.updates) / len(run.updates)
        lat += [x - tc for x in commit_latencies(rec.speech, run.commits)]
    assert sum(lat) / len(lat) == pytest.approx(commit_interval(1.0, 0.0, 2, 0.0, 0.05)[1], abs=0.08), \
        "HINT: one confirming update costs exactly one chunk. Measure from the word end."
