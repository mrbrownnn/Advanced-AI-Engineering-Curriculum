"""BREAK: starter/bugged_service.py runs, reports sane counters, and is wrong.

Needs your accept_prob and residual. Measure it, find the cause, and fix it in place.
"""
from bugged_service import Service

P = [0.5, 0.3, 0.2]
Q = [0.2, 0.2, 0.6]
N = 4000
HINT = ("HINT: list the assumptions behind the guarantee in Lesson 5.5 and test each one on recorded "
        "cycles. Start with the drafts that were accepted and the drafts that were not.")


def first_tokens(gamma):
    svc = Service([P] * 3, [Q] * 3, gamma, seed=11)
    counts = [0, 0, 0]
    for request in range(N):
        counts[svc.step(request, 0, 0)[0]] += 1
    return svc, [c / N for c in counts]


def test_service_output_matches_the_target():
    for gamma in (1, 3):
        _, freq = first_tokens(gamma)
        assert max(abs(f - p) for f, p in zip(freq, P)) < 0.04, \
            f"gamma={gamma}: first token frequencies {freq}, target {P}. {HINT}"


def test_service_is_still_replayable():
    a, b = (Service([P] * 3, [Q] * 3, 3, seed=2) for _ in range(2))
    assert [a.step(7, c, 0) for c in range(50)] == [b.step(7, c, 0) for c in range(50)], \
        "HINT: the fix must keep each random number a function of (seed, request, cycle, slot)."
