from types import SimpleNamespace as NS

import pytest

from stages import chain_and_end_to_end, conditional_rates, delta_e2e, earliest_failure, fifo_times, reached, stage_counts


def trace(n, correct=None):
    """Needed event passes the first n stages (n = 5: used). `correct` overrides the answer."""
    sets = [frozenset({7}) if n > i else frozenset({1}) for i in range(4)]
    ok = n == 5 if correct is None else correct
    return NS(probe=NS(needed=7, expected="x-1"), stored=sets[0], valid=sets[1], selected=sets[2], placed=sets[3],
              answer="x-1" if ok else "unknown")


def cohort(reach, bypass=0):
    """reach = [N0..N5] of Lesson 11.6."""
    out = []
    for n in range(6):
        k = reach[n] - (reach[n + 1] if n < 5 else 0)
        out += [trace(n, correct=(n == 5) or (n < 4 and i < bypass)) for i in range(k)]
        bypass = max(0, bypass - k) if n < 4 else bypass
    return out


LESSON = [200, 180, 162, 130, 117, 94]


def test_lesson_cohort():
    ts = cohort(LESSON, bypass=6)
    assert stage_counts(ts) == LESSON, "HINT: a correct answer without the record in the prompt did not use the record"
    r = conditional_rates(LESSON)
    assert [round(x, 3) for x in r] == [0.9, 0.9, 0.802, 0.9, 0.803], "HINT: each denominator is the previous count"
    out = chain_and_end_to_end(ts)
    assert out == {"chain_rate": pytest.approx(0.47), "end_to_end_rate": pytest.approx(0.50), "bypass": 6}, (
        "HINT: the six lucky answers belong to one rate and not to the other")


def test_oracle_selection_cohort():
    counts = [200, 180, 162, 162, 146, 117]
    r = conditional_rates(counts)
    assert r[2] == 1.0 and round(r[3], 3) == 0.901 and round(r[4], 3) == 0.801
    assert chain_and_end_to_end(cohort(counts))["chain_rate"] == pytest.approx(0.585)


def test_stages_are_nested():
    t = trace(2)
    t.placed = frozenset({7})
    t.answer = "x-1"
    assert reached(t) == 2, "HINT: the event came into the prompt by another path, not through selection"
    assert earliest_failure(t) == "selected"
    assert [earliest_failure(trace(n)) for n in range(6)] == ["stored", "valid", "selected", "placed", "used", None]


def test_mismatched_denominators_are_refused():
    with pytest.raises(ValueError):
        conditional_rates([200, 180, 130, 150, 117, 94])
    assert conditional_rates([10, 0, 0, 0, 0, 0]) == [0.0, None, None, None, None], "HINT: 0 of 0 is not a rate"


def test_latency_delta():
    assert delta_e2e(700, 1500, 2000) == 200, "HINT: README Lesson 11.5; positive means slower"
    assert delta_e2e(100, 1500, 2000) == -400


def test_fifo_times():
    assert fifo_times([0, 100, 200], [50, 50, 50]) == [50, 50, 50], "HINT: no queue when each request finds the server idle"
    assert fifo_times([0, 0, 0], [50, 50, 50]) == [50, 100, 150], "HINT: later requests wait for earlier ones"
    assert fifo_times([0, 10, 500], [100, 20, 5]) == [100, 110, 5], "HINT: the server becomes idle again after a gap"
