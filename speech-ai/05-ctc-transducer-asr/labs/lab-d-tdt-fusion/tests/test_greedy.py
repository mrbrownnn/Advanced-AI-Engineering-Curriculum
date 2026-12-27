import itertools
import math

import numpy as np
import pytest

from greedy import (Step, batched_calls, head_kind, rnnt_calls, rnnt_greedy, tdt_greedy, tdt_log_likelihood,
                    tdt_min_calls, tokens_of)

D = (0, 1, 2, 3, 4)


def limited(joint, budget=60):
    """Stop a decoder that never reaches the last frame."""
    calls = [0]

    def wrapped(t, out):
        calls[0] += 1
        assert calls[0] <= budget, "HINT: the decoder does not advance. Which outputs can leave it at the same frame forever?"
        return joint(t, out)
    return wrapped


def script(table, vocab, n_dur=0):
    """A joint that looks up (t, tokens so far) -> (symbol, duration index)."""
    def joint(t, out):
        k, d = table[t, tuple(out)]
        z = np.zeros(vocab + 1 + n_dur)
        z[k] = 1.0
        if n_dur:
            z[vocab + 1 + d] = 9.0                      # larger than any token logit on purpose
        return z
    return limited(joint)


def test_widths():
    assert head_kind(1030, 1024, 5) == "tdt" and head_kind(1025, 1024, 5) == "rnnt" and head_kind(518, 512, 5) == "tdt", \
        "HINT: Lesson 5.5: pieces + 1 blank + durations."
    with pytest.raises(ValueError):
        head_kind(1029, 1024, 5)


def test_tdt_lesson_trace():
    table = {(0, ()): (2, 2), (2, ()): (0, 1), (3, (0,)): (1, 0), (3, (0, 1)): (2, 4), (7, (0, 1)): (2, 4)}
    steps = tdt_greedy(script(table, 2, 5), 10, 2, D)
    assert [tuple(s) for s in steps] == [(0, 2, 2), (2, 0, 1), (3, 1, 0), (3, 2, 4), (7, 2, 4)], \
        "HINT: this is the 'hi' table of Lesson 5.5: five calls, and the last one passes the end."
    assert tokens_of(steps, 2) == [0, 1]


def test_tdt_always_advances():
    def never_moves(t, out):
        return np.array([0., 1., 9., 0, 0, 0, 0])       # blank, duration 0
    steps = tdt_greedy(limited(never_moves), 4, 2, D[:4])
    assert [s.advance for s in steps] == [1] * 4, "HINT: a blank with duration 0 is forced to 1."

    def babbles(t, out):
        return np.array([1., 0., 0., 9., 0, 0, 0])      # token 0, duration 0
    steps = tdt_greedy(limited(babbles), 3, 2, D[:4], max_symbols=2)
    assert [s.advance for s in steps] == [0, 1] * 3, "HINT: the max_symbols-th zero in a row moves on, token kept."


def test_rnnt_trace_and_limit():
    table = {(0, ()): (2, 0), (1, ()): (0, 0), (1, (0,)): (1, 0), (1, (0, 1)): (2, 0), (2, (0, 1)): (2, 0)}
    steps = rnnt_greedy(script(table, 2), 3, 2)
    assert [tuple(s) for s in steps] == [(0, 2, 1), (1, 0, 0), (1, 1, 0), (1, 2, 1), (2, 2, 1)], \
        "HINT: a token keeps the frame; a blank leaves it."
    assert len(steps) == rnnt_calls(3, 2) == 5
    assert len(rnnt_greedy(limited(lambda t, o: np.array([1., 0, 0])), 4, 2, max_symbols=3)) == 12, \
        "HINT: at the limit go to the next frame without another call."


def test_wrong_width_fails_loudly():
    with pytest.raises(ValueError):
        rnnt_greedy(lambda t, o: np.zeros(1030), 2, 1024)
    with pytest.raises(ValueError):
        tdt_greedy(lambda t, o: np.zeros(1025), 2, 1024, D)


def test_call_bounds():
    assert tdt_min_calls(125, 30, 4) == 32 and rnnt_calls(125, 30) == 155, "HINT: Lesson 5.5 worked example."
    assert tdt_min_calls(375, 90, 4) == 94 and tdt_min_calls(375, 90, 8) == 90, "HINT: which limit is active?"


def test_batched_calls():
    a = [Step(0, 9, 4), Step(4, 9, 4)]
    b = [Step(0, 9, 1), Step(1, 3, 0), Step(1, 4, 0), Step(1, 9, 3), Step(4, 9, 4)]
    c = [Step(2, 9, 2)]
    assert batched_calls([a], "lockstep") == batched_calls([a], "independent") == 2, "HINT: a batch of one is its trace."
    assert batched_calls([a, b], "independent") == 5 and batched_calls([a, b, c], "lockstep") == 6, \
        "HINT: shared clock: frame 0 once, frame 1 three times, frames 2 and 4 once each."
    with pytest.raises(ValueError):
        batched_calls([a], "other")


def random_nodes(t, u, vocab, durations, seed):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(t, u + 1, vocab + 1)), rng.normal(size=(t, u + 1, len(durations)))
    return a - np.logaddexp.reduce(a, -1, keepdims=True), b - np.logaddexp.reduce(b, -1, keepdims=True)


def test_tdt_likelihood_equals_enumeration():
    for t, y, durations, seed in [(3, [1, 0], (0, 1, 2), 0), (4, [2], (0, 1, 2, 3), 1), (3, [], (1, 2), 2), (4, [0, 0, 1], (0, 1, 3), 3)]:
        tok, dur = random_nodes(t, len(y), 3, durations, seed)
        total = 0.0
        for n in range(1, t + len(y) + 1):
            for arcs in itertools.product([(k, i) for k in (0, 1) for i in range(len(durations))], repeat=n):
                i = j = 0
                lp = 0.0
                for is_token, di in arcs:
                    d = durations[di]
                    if i >= t or (is_token and j >= len(y)) or (not is_token and d == 0):
                        lp = None
                        break
                    lp += dur[i, j, di] + tok[i, j, y[j] if is_token else 3]
                    i, j = i + d, j + is_token
                if lp is not None and i == t and j == len(y):
                    total += math.exp(lp)
        got = math.exp(tdt_log_likelihood(tok, dur, y, durations))
        assert math.isclose(got, total, rel_tol=1e-9), \
            f"HINT: T {t}, targets {y}, durations {durations}: {got} vs {total}. Blank with 0? Landing past T?"
