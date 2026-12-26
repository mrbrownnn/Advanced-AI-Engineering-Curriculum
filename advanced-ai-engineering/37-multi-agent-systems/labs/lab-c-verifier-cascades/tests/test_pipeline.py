import math
from dataclasses import replace

import pytest
from config import Config, Output
from pipeline import p_eff, p_end, produce, run_task, verify


def rate(cfg, n=6000):
    return sum(run_task(cfg, i).success for i in range(n)) / n


def close(measured, expected, n=6000):
    return abs(measured - expected) <= 4 * math.sqrt(expected * (1 - expected) / n)


def test_lesson_37_4_numbers():
    assert round(p_end(0.95, 10), 3) == 0.599 and round(p_end(0.95, 20), 3) == 0.358
    assert p_eff(0.95, 0.5) == pytest.approx(0.975), "HINT: Lesson 37.4 worked example"
    assert round(p_end(p_eff(0.95, 0.5), 20), 3) == 0.603
    assert p_eff(0.95, 0.5, 0.6) == pytest.approx(0.96) and round(p_end(0.96, 20), 3) == 0.442


def test_produce():
    assert produce(0.5, 0.1, 0.4, 0.5) == Output(False)
    assert produce(0.3, 0.1, 0.4, 0.5) == Output(True, "field")
    assert produce(0.3, 0.9, 0.4, 0.5) == Output(True, "reasoning")


def test_verifier_rules():
    bad, odd = Output(True, "field"), Output(True, "reasoning")
    det = Config(verifier="deterministic")
    assert not verify(det, bad, 0.0, 0.99) and verify(det, odd, 0.99, 0.0)
    same = Config(verifier="same_context", v=0.7, rho_same=0.6, rho_diff=0.2)
    assert verify(same, bad, 0.5, 0.0) and not verify(same, bad, 0.7, 0.0), "HINT: the blind spot"
    assert not verify(replace(same, verifier="different_context"), bad, 0.5, 0.0)
    assert not verify(same, bad, 0.0, 0.0, planted=True), "HINT: a planted error shares nothing"
    assert verify(same, Output(False), 0.0, 0.0)
    with pytest.raises(ValueError):
        verify(Config(), bad, 0, 0)
    with pytest.raises(ValueError):
        run_task(Config(verifier="oracle"), 0)


@pytest.mark.parametrize("k", [3, 10])
def test_zero_correlation_matches_the_formulas(k):
    cfg = Config(k=k, p=0.85, rho_same=0.0)
    assert close(rate(cfg), p_end(0.85, k)), "HINT: without a verifier only the producer matters"
    got = rate(replace(cfg, verifier="same_context"))
    assert close(got, p_end(p_eff(0.85, 0.7), k)), "HINT: stages and tasks must draw independently"


def test_correlation_costs_success():
    cfg = Config(k=10, p=0.85, verifier="same_context")
    assert close(rate(cfg), p_end(p_eff(0.85, 0.7, 0.6), 10))


def test_retry_is_single_and_unchecked():
    cfg = Config(k=8, p=0.5, verifier="different_context", v=1.0, rho_diff=0.0, retry_success=0.5)
    stages = [s for i in range(300) for s in run_task(cfg, i).stages]
    assert all((s.retried is not None) == (s.accepted is False) for s in stages)
    wrong = [s.retried.wrong for s in stages if s.retried is not None]
    assert 0.45 < sum(wrong) / len(wrong) < 0.55, "HINT: the retry has its own draw"


def test_verifiers_see_the_same_producer():
    firsts = [[s.first for i in range(50) for s in run_task(Config(verifier=v, p=0.7), i).stages]
              for v in ("none", "same_context", "deterministic")]
    assert firsts[0] == firsts[1] == firsts[2], "HINT: key the producer draws without the verifier"
