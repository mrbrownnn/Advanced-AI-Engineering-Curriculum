import numpy as np
import pytest

import estimator as est
from sim import Config, Counts, draw_counts


def test_lesson_39_2_worked_numbers():
    assert est.ipw_share(160, 200, 0.02, 0.10) == pytest.approx(0.8), "HINT: Lesson 39.2 worked example."
    assert est.ipw_share(420, 360, 0.03, 0.06) == pytest.approx(0.70), "HINT: Lesson 39.2 guided practice."
    with pytest.raises(ValueError):
        est.ipw_share(1, 1, 0.0, 0.5)


def test_propensities_condition_on_the_answer():
    c = Counts(1000, 50, 40, arm_sat_up=6, arm_sat_quiet=94, arm_unsat_down=10, arm_unsat_quiet=40)
    assert est.propensities(c) == pytest.approx((0.06, 0.20)), "HINT: P(volunteer | answer), not P(answer | volunteer)."
    with pytest.raises(ValueError):
        est.propensities(Counts(1000, 50, 40, 0, 10, 3, 3))


def test_strata_are_weighted_by_exposures():
    # Two strata with shares 0.9 and 0.2; the first has 80% of exposures and few thumbs.
    a = Counts(8000, up=72, down=16, arm_sat_up=9, arm_sat_quiet=891, arm_unsat_down=2, arm_unsat_quiet=98)
    b = Counts(2000, up=80, down=640, arm_sat_up=20, arm_sat_quiet=80, arm_unsat_down=160, arm_unsat_quiet=240)
    assert est.ipw_estimate({"a": a, "b": b}) == pytest.approx(0.8 * 0.9 + 0.2 * 0.2), (
        "HINT: per stratum first. Then ask which counts say how big each stratum is.")
    assert est.naive_share({"a": a, "b": b}) == pytest.approx(152 / 808)


def _sweep(cfg, seeds=200, n=100_000, boot=300):
    errs, hits = [], 0
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        c = draw_counts(cfg, n, rng)
        errs.append(est.ipw_estimate(c) - cfg.true_share())
        lo, hi = est.bootstrap_ci(c, boot, rng)
        hits += lo <= cfg.true_share() <= hi
    return float(np.mean(errs)), hits / seeds


def test_interval_coverage_when_the_arm_is_representative():
    bias, cover = _sweep(Config())
    assert abs(bias) < 0.005, "HINT: with gamma=0 nothing hidden links answering to satisfaction."
    # 200 seeds at 95% nominal: standard error 0.015, so allow about 3.5 of them.
    assert 0.90 <= cover <= 0.995, (
        f"HINT: coverage {cover:.3f}. Which uncertain quantities does your bootstrap redraw?")


def test_hidden_severity_defeats_weighting_on_observables():
    bias, cover = _sweep(Config(gamma=0.8), seeds=40)
    assert bias > 0.03 and cover < 0.5, "HINT: the arm's answerers are no longer typical of their class."


def test_complete_answers_in_the_arm_change_the_picture():
    bias, _ = _sweep(Config(gamma=0.8, prompt_answer=1.0), seeds=40, boot=10)
    assert abs(bias) < 0.006, "HINT: estimate propensities only from the arm's answers."


def test_wider_interval_at_higher_level_and_deterministic():
    c = draw_counts(Config(), 50_000, np.random.default_rng(1))
    a = est.bootstrap_ci(c, 500, np.random.default_rng(2), 0.95)
    b = est.bootstrap_ci(c, 500, np.random.default_rng(2), 0.50)
    assert a[0] < b[0] < b[1] < a[1], "HINT: use the level argument."
    assert a == est.bootstrap_ci(c, 500, np.random.default_rng(2), 0.95)
