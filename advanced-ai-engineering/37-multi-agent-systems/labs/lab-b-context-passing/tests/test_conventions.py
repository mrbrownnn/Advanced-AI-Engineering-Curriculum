import pytest
from conventions import conflict_rate, conflicts, write_document, writer_context
from transcript import Message, decision_log

TASK = Message("user", "task", 500, "write the API spec")


def sec(text):
    return Message("w", "final", 1, text)


def test_checker():
    a = sec("date_format=us id_style=uuid")
    assert conflicts([a, a]) == set()
    assert conflicts([a, sec("date_format=epoch id_style=uuid")]) == {"date_format"}
    assert conflicts([a, sec("Findings: x=1 x=2")]) == set(), "HINT: only declared conventions count"


def test_who_reads_what():
    log, prev = decision_log(0), [sec("id_style=slug")]
    assert writer_context("isolated", TASK, log, prev) == [TASK], "HINT: isolated means isolated"
    assert writer_context("shared_log", TASK, log, prev) == [TASK, log]
    assert writer_context("single_writer", TASK, log, prev) == [TASK, *prev]
    with pytest.raises(ValueError):
        writer_context("gossip", TASK, log, prev)


def test_rates():
    assert conflict_rate("isolated", TASK, 4, 200, bias=0.6) > 0.8
    assert conflict_rate("shared_log", TASK, 4, 200, bias=0.6) == 0.0
    assert conflict_rate("single_writer", TASK, 4, 200, bias=0.6) == 0.0, \
        "HINT: does the single writer see its own earlier choices?"
    assert conflict_rate("isolated", TASK, 4, 200, bias=1.0) == 0.0
    assert conflict_rate("shared_log", TASK, 4, 200, bias=0.6, adherence=0.5) > 0.5


def test_input_tokens():
    assert write_document("isolated", TASK, 4, 0, 0.6)[1] == 2000
    assert write_document("shared_log", TASK, 4, 0, 0.6)[1] == 4 * 620
    assert write_document("single_writer", TASK, 4, 0, 0.6)[1] == 2000 + 600 * 6, \
        "HINT: one growing context is re-read for every section"
