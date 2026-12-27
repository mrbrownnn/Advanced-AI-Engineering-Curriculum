"""BREAK: starter/bugged_cluster.py gives a plausible interval, and it is wrong.

Measure it, find the cause, and fix it in place. It does not use your bootstrap.py, but you may
compare the two.
"""
import numpy as np

from bugged_cluster import interval, speaker_bootstrap

HINT = ("HINT: each Replicate records what was drawn and how many words were used. Take a test set in "
        "which you know what both must be.")
G, M = 24, 5                                   # 24 speakers, 5 utterances each, 10 words each
SPEAKER = np.repeat(np.arange(G), M)
WORDS = np.full(G * M, 10)
RATE = np.linspace(0, 4, G).round().astype(int)
ERRORS = np.repeat(RATE, M)


def test_interval_has_the_width_that_theory_gives():
    reps = speaker_bootstrap(ERRORS, WORDS, SPEAKER, 3000, seed=1)
    lo, hi = interval(reps)
    want = 2 * 1.96 * (RATE / 10).std() / np.sqrt(G)        # all speakers have the same number of words
    assert abs((hi - lo) / want - 1) < 0.12, f"width {hi - lo:.4f}, normal approximation {want:.4f}. {HINT}"


def test_replicates_match_their_own_record():
    for r in speaker_bootstrap(ERRORS, WORDS, SPEAKER, 50, seed=2):
        want = np.mean([RATE[s] / 10 for s in r.speakers])
        assert abs(r.wer - want) < 1e-9, f"drawn {r.speakers}: WER {r.wer:.4f}, by hand {want:.4f}. {HINT}"


def test_unequal_speakers_and_seed():
    speaker, words, errors = np.array([4, 4, 8]), np.array([10, 30, 5]), np.array([1, 3, 5])
    a, b = (speaker_bootstrap(errors, words, speaker, 40, seed=3) for _ in range(2))
    assert a == b, "HINT: keep the result a function of the seed."
    assert {round(r.wer, 6) for r in a} == {0.1, round(9 / 45, 6), 1.0}, \
        "HINT: pool errors and words over the drawn speakers, then divide."
