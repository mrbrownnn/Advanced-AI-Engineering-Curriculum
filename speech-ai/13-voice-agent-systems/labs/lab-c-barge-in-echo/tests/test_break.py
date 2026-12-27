"""BREAK: the history must match the loudspeaker recording in every situation of the script."""
import pytest
from controller import BargeInConfig
from scene import SCRIPT, make_script
from session import run_session

HINT = ("HINT: compare heard_by_history with heard_on_recording, reply by reply, and look at the event log of "
        "the replies that disagree. What happened in them that did not happen in the others?")


@pytest.mark.parametrize("flush", [True, False])
def test_history_equals_what_was_heard(flush):
    logs = run_session(make_script(1, 3), BargeInConfig(), flush=flush)
    assert len(logs) == len(SCRIPT)
    wrong = [(log.label, log.heard_by_history, log.heard_on_recording) for log in logs
             if log.heard_by_history != log.heard_on_recording]
    assert not wrong, f"(situation, history, recording): {wrong}. {HINT}"
