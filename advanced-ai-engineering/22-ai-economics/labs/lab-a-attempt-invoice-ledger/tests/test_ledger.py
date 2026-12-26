import pytest
from ledger import OUTCOMES, Ledger
from records import Attempt, Task, Usage


def att(aid, task, status="ok", latency=1.0, correct=True, **kw):
    return Attempt(aid, task, "m", Usage(10, output=1), status, latency,
                   correct=correct if status == "ok" else None, **kw)


def build(rows, admitted=True, slo=8.0):
    led = Ledger(slo)
    led.offer(Task("t", admitted))
    for r in rows:
        led.record(r)
    return led


@pytest.mark.parametrize("rows,expected", [
    ([att("1", "t")], "success"),
    ([att("1", "t", "error"), att("2", "t")], "success"),
    ([att("1", "t"), att("2", "t", "error")], "failed"),
    ([], "failed"),
    ([att("1", "t", correct=False)], "invalid"),
    ([att("1", "t", policy_ok=False)], "invalid"),
    ([att("1", "t", latency=8.01)], "late"),
    ([att("1", "t", latency=8.0)], "success"),
    ([att("1", "t", latency=9.0, correct=False)], "invalid"),
])
def test_outcome(rows, expected):
    assert build(rows).outcome("t") == expected, "HINT: only the terminal attempt decides, once per root task"


def test_ledger_refuses_bad_rows():
    led = build([att("1", "t", "error")])
    with pytest.raises(ValueError):
        led.record(att("1", "t"))
    with pytest.raises(ValueError):
        led.record(att("2", "nobody"))
    with pytest.raises(ValueError):
        led.offer(Task("t", True))
    with pytest.raises(ValueError):
        build([att("1", "t")], admitted=False)
    assert [a.status for a in led.attempts_for("t")] == ["error"], "HINT: rows are never replaced"


def test_counts_partition_offered():
    led = Ledger(8.0)
    for i in range(6):
        led.offer(Task(f"t{i}", admitted=i != 0))
    led.record(att("a", "t1"))
    led.record(att("b", "t2", "error"))
    led.record(att("c", "t2"))
    led.record(att("d", "t3", correct=False))
    led.record(att("e", "t4", latency=20))
    c = led.counts()
    assert sum(c[o] for o in OUTCOMES) == c["offered"] == 6, "HINT: every offered task ends in one bucket"
    assert (c["accepted"], c["attempts"], c["success"], c["rejected"]) == (5, 5, 2, 1), \
        "HINT: a retry adds an attempt, not a task"
