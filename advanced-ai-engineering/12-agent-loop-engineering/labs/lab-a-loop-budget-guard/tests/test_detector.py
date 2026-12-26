"""Lab A: stop policies (Lesson 12.4)."""
from detector import StateDeltaDetector, StepView, action_signature

HID = "HINT: compare what the tool said, not the envelope around it. IDs and timestamps always change."
HPROG = "HINT: did any externally grounded value improve on the best seen so far?"
HREP = "HINT: a repeat needs an earlier turn with the same action AND the same content since the last progress."


def feed(det, rows):
    """rows: (signature, data, subgoals, version). Returns (turn number, reason) of the first stop."""
    for i, (sig, data, sub, ver) in enumerate(rows, 1):
        why = det.observe(StepView(sig, data, sub, ver, call_id=f"c{i}", t_s=i * 0.7))
        if why:
            return i, why
    return None


def test_signature_is_canonical():
    assert action_signature("t", {"a": 1, "b": 2}) == action_signature("t", {"b": 2, "a": 1}), "HINT: sort the keys."
    sigs = {action_signature("t", {"a": 1}), action_signature("t", {"a": 2}), action_signature("u", {"a": 1}),
            action_signature("t", {"a": "1"}), action_signature("t", {"a": 1}, "done")}
    assert len(sigs) == 5, "HINT: tool, kind, value and value type must all matter."


def test_lesson_12_4_poll_pair():
    stale = [("poll(job-7)", "40%", 0, 4)] * 8
    moving = [("poll(job-7)", f"{i}0%", 0, i) for i in range(1, 9)]
    assert feed(StateDeltaDetector(3, 50), moving) is None, f"stopped a job that advances. {HPROG}"
    # turn 1 is progress to version 4, turn 2 is the first flat turn, turns 3-5 repeat it
    assert feed(StateDeltaDetector(3, 50), stale) == (5, "cycle"), HID


def test_same_text_but_version_advances():
    rows = [("poll", "running", 0, i) for i in range(1, 12)]
    assert feed(StateDeltaDetector(2, 4), rows) is None, HPROG


def test_alternating_plans_are_a_cycle():
    rows = [("A", "saved", 0, 0), ("B", "saved", 0, 0)] * 6
    assert feed(StateDeltaDetector(3, 50), rows) == (5, "cycle"), f"A, B, A, B, A. {HREP}"


def test_state_that_swings_back_is_not_progress():
    rows = [("A", "x", 0, 2), ("B", "y", 0, 1)] * 8
    assert feed(StateDeltaDetector(3, 50), rows) == (6, "cycle"), f"versions 2, 1, 2, 1... {HPROG}"


def test_novel_text_without_progress_hits_patience():
    rows = [(f"search {i}", f"page {i}", 0, 0) for i in range(30)]
    assert feed(StateDeltaDetector(3, 10), rows) == (10, "no_progress"), \
        "HINT: new text is not verified progress, but it is not a cycle either."


def test_a_new_action_interrupts_the_run_of_repeats():
    rows = [("A", "x", 0, 0)] * 3 + [("C", "z", 0, 0)] + [("A", "x", 0, 0)] * 2
    assert feed(StateDeltaDetector(3, 50), rows) is None, "HINT: `window` consecutive repeats."


def test_same_action_new_content_is_not_a_repeat():
    rows = [("check", f"draft {i} fails", 0, 0) for i in range(6)]
    assert feed(StateDeltaDetector(3, 50), rows) is None, HREP


def test_progress_forgets_the_flat_turns():
    flat = [("A", "x", 0, 0)] * 3
    rows = flat + [("A", "x", 1, 0)] + [("A", "x", 1, 0)] * 3
    assert feed(StateDeltaDetector(3, 50), rows) is None, HPROG
    assert feed(StateDeltaDetector(3, 4), rows + [("A", "x", 1, 0)]) == (8, "cycle"), \
        "HINT: if both rules fire on one turn, report the cycle."
