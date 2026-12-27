"""BREAK: starter/bugged_session.py trims its buffer, looks healthy on the dashboard, and is wrong.

Needs your serve and capacity functions. Measure it, find the cause, and fix it in place.
"""
from bugged_session import Session
from capacity import diagnose, service_growth
from load import make_jobs
from server import serve

HINT = ("HINT: run ONE stream for 20 minutes and split its service time into t_e and t_d. Which part moves, "
        "and what does that part depend on in load.py?")


def test_one_stream_costs_the_same_after_twenty_minutes():
    alone = serve(make_jobs(Session, 1, 1.0))
    assert max(d.job.buffer_s for d in alone) <= 16, "HINT: trimming must keep working."
    growth = service_growth(alone[60:])
    assert 0.95 < growth < 1.05, f"service time grew by a factor of {growth:.2f}. {HINT}"


def test_two_streams_are_healthy():
    alone, loaded = (serve(make_jobs(Session, n, 1.0)) for n in (1, 2))
    assert diagnose(alone, loaded) == "healthy", HINT


def test_the_decoder_still_gets_recent_text():
    jobs = make_jobs(Session, 1, 1.0)
    s = Session(1.0)
    prompts = [s.on_update()["prompt"] for _ in range(120)]
    assert jobs and prompts[-1] >= 20, "HINT: dropping the prompt altogether is not a fix."
