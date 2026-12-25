import random

import pytest

import corpus
import counting
import toytok

REQ = {"system": "Answer briefly.", "tools": [{"name": "search", "parameters": {"q": "string"}}],
       "state": "indent=spaces", "memory": ["prefers short answers", "works on billing"],
       "evidence": [{"id": "d1", "text": "Retries need an idempotency key."}],
       "history": [{"role": "user", "content": "hi", "images": [[64, 64]]},
                   {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "search", "args": {"q": "retry"}}]},
                   {"role": "tool", "tool_call_id": "c1", "content": "[1,2,3]"}],
       "input": "What should I do?"}


@pytest.mark.parametrize("protocol", toytok.PROTOCOLS)
@pytest.mark.parametrize("rev", toytok.REVISIONS)
def test_ledger_reconciles_with_server_usage(protocol, rev):
    led = counting.exact_ledger(REQ, protocol, rev)
    assert set(led) == set(counting.CATEGORIES), "HINT: every category is a row, also when it is empty"
    assert sum(led.values()) == toytok.server_usage(REQ, protocol, rev), (
        "HINT: a category is missing or counted twice, or the tokenizer revision was not passed on")


def test_hidden_tokens_are_framing_not_content():
    led1, led2 = (counting.exact_ledger(REQ, p) for p in toytok.PROTOCOLS)
    assert led1["system"] == toytok.count(REQ["system"]), "HINT: the system row is the text you wrote, without role markers"
    assert led2["framing"] > led1["framing"] and led2["tools"] == led1["tools"], (
        "HINT: the second protocol adds hidden text to the tools block. The caller did not write it. Which row owns it?")


def test_unused_categories_are_zero():
    led = counting.exact_ledger({"input": "hello"})
    assert led["history"] == 0 and led["framing"] > 0, "HINT: a one-line request still pays for role markers"


def test_heuristic_rounds_up():
    assert [counting.heuristic_count(t) for t in ("", "a", "abcd", "abcde")] == [0, 1, 1, 2], (
        "HINT: a partial token still occupies a token")


def test_message_estimate_matches_section_05():
    m = {"role": "tool", "tool_call_id": "x" * 20, "content": "y" * 4000}
    assert counting.approx_message_tokens(m) == 1009, "HINT: README Section 05 works this example out step by step"
    assert counting.approx_message_tokens({"role": "user", "content": "abc"}) == 5, "HINT: round once, after adding the characters"


def test_error_summary_keeps_sign_and_size():
    s = [{"stratum": "x", "exact": 100, "heuristic": 80}, {"stratum": "x", "exact": 100, "heuristic": 120},
         {"stratum": "y", "exact": 10, "heuristic": 15}]
    out = counting.error_summary(s)
    assert out["x"]["mean_signed"] == pytest.approx(0) and out["x"]["mean_abs"] == pytest.approx(0.2), (
        "HINT: errors that cancel in the mean still break single requests")
    assert out["x"]["worst_under"] == pytest.approx(-0.2) and out["y"]["worst_under"] == 0.0, "HINT: an over-count is not an under-count"
    assert out["x"]["n"] == 2


def _samples(seed):
    rng = random.Random(seed)
    return [{"stratum": rng.choice("abc"), "heuristic": rng.randint(5, 400), "exact": rng.randint(5, 800)} for _ in range(300)]


def test_margin_covers_every_calibration_sample_and_is_tight():
    samples = _samples(1)
    rates = counting.calibrate_margin(samples)
    slack = {}
    for s in samples:
        reserved = s["heuristic"] + counting.margin_tokens(s["stratum"], s["heuristic"], rates)
        assert reserved >= s["exact"], "HINT: the margin does not cover a sample it was fitted on. What is the rate a fraction of?"
        slack[s["stratum"]] = min(slack.get(s["stratum"], 10**9), reserved - s["exact"])
    assert max(slack.values()) == 0, "HINT: the worst sample of each stratum should be covered exactly, not generously"


def test_no_negative_margin_and_no_guess_for_unknown_stratum():
    rates = counting.calibrate_margin([{"stratum": "x", "exact": 50, "heuristic": 80}])
    assert counting.margin_tokens("x", 80, rates) == 0, "HINT: an over-count needs no margin, and never a negative one"
    with pytest.raises(counting.UncalibratedStratum):
        counting.margin_tokens("never_measured", 80, rates)


def test_error_depends_on_stratum_and_revision():
    msgs = corpus.messages(5, seed=3)
    out = {}
    for rev in toytok.REVISIONS:
        rows = [{"stratum": s, "exact": toytok.server_usage({"history": [m], "input": ""}, rev=rev) - toytok.server_usage({"input": ""}, rev=rev),
                 "heuristic": counting.approx_message_tokens(m)} for s, m in msgs]
        out[rev] = counting.error_summary(rows)
    assert out["toy-v1"] != out["toy-v2"], "HINT: a margin belongs to one tokenizer revision"
