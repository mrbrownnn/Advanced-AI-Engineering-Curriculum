from heard import false_stops_per_minute, heard_words, history_entry, stop_terms

ENDS = [1.05, 1.30, 1.62, 1.90, 2.25, 2.60, 3.05, 3.35, 3.70]
WORDS = list("abcdefghi")


def test_lesson_worked_example():
    assert [heard_words(ENDS, t) for t in (3.2, 3.6, 2.0, 0.0)] == [7, 8, 4, 0], \
        "HINT: Lesson 13.4. A word counts when it has finished."
    assert heard_words(ENDS, 1.05) == 1, "HINT: e_i <= t_played."


def test_history_entry():
    assert history_entry(WORDS, ENDS, 2.0) == "a b c d [interrupted]", "HINT: heard words, then the marker."
    assert history_entry(WORDS, ENDS, 0.5) == "[interrupted]", "HINT: the reply started, but no word was heard."
    assert history_entry(WORDS, ENDS, 3.70) == "a b c d e f g h i", "HINT: everything was heard."


def test_stop_terms():
    assert stop_terms(1000, 1200, 1260, 1660) == {"detect": 200, "cancel": 60, "flush": 400, "total": 660}, \
        "HINT: Lesson 13.4: 200 + 60 + 400 without a flush."


def test_rate_uses_audio_that_was_played():
    assert false_stops_per_minute(3, 90_000) == 2.0, "HINT: per minute, and 60,000 ms are one minute."
