import pytest
from config import Config, Output, Stage, Trace
from metrics import (BAD_CHECK, NO_CHECK, amplification, catch_rate, cohen_kappa, implied_rho,
                     mast_code, mast_counts, planted_catch_rate, success_rate)

OK, F, R = Output(False), Output(True, "field"), Output(True, "reasoning")


def tr(verifier, *stages):
    return Trace(0, verifier, tuple(Stage(j, *s) for j, s in enumerate(stages)))


def test_catch_rate_is_over_errors():
    t = tr("same_context", (OK, True), (F, False, OK), (F, True), (R, True))
    assert catch_rate([t]) == pytest.approx(1 / 3), "HINT: right outputs are not catches"
    with pytest.raises(ValueError):
        catch_rate([tr("none", (F, None))])


def test_planted_and_implied_correlation():
    cfg = Config(verifier="same_context", v=0.7, rho_same=0.6)
    assert abs(planted_catch_rate(cfg, 5000) - 0.7) < 0.03, "HINT: planted errors have no blind spot"
    det = Config(verifier="deterministic", field_share=0.4)
    assert abs(planted_catch_rate(det, 5000) - 0.4) < 0.03
    assert implied_rho(0.28, 0.7) == pytest.approx(0.6)
    with pytest.raises(ValueError):
        implied_rho(0.0, 0.0)


def test_two_amplifications():
    traces = [tr("same_context", (F, False, OK), (R, False, OK)), tr("same_context", (OK, True), (F, True))]
    task, trace = amplification(traces, sas_success=0.75, sas_errors_per_task=0.25)
    assert success_rate(traces) == 0.5 and task == pytest.approx(2.0), "HINT: ratio of failure rates"
    assert trace == pytest.approx(6.0), "HINT: caught errors still count in the trace"
    again = [tr("same_context", (F, False, R))]
    assert amplification(again, 0.5, 1.0)[1] == 2.0, "HINT: a wrong retry is one more error"


def test_mast_coding():
    assert mast_code(tr("none", (F, None))) == NO_CHECK
    assert mast_code(tr("same_context", (F, True))) == BAD_CHECK
    assert mast_code(tr("same_context", (F, False, R))) == NO_CHECK
    assert mast_code(tr("deterministic", (R, True))) == NO_CHECK, "HINT: it never looked at that"
    assert mast_code(tr("deterministic", (F, True))) == BAD_CHECK
    assert mast_code(tr("same_context", (F, False, OK))) is None
    first = tr("same_context", (F, True), (F, False, R))
    assert mast_code(first) == BAD_CHECK, "HINT: code the first failing stage"
    assert mast_counts([first, tr("none", (F, None)), tr("none", (OK, None))]) == {BAD_CHECK: 1, NO_CHECK: 1}


def test_kappa():
    assert cohen_kappa(list("xxyy"), list("xyyy")) == pytest.approx(0.5)
    assert cohen_kappa(["x"] * 3, ["x"] * 3) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])
