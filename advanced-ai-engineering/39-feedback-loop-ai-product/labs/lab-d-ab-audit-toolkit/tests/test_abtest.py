import numpy as np
import pytest

import abtest as ab
import sim


@pytest.mark.parametrize("obs,chi2,p", [((50_500, 49_500), 10.0, 1.57e-3), ((50_600, 49_400), 14.4, 1.48e-4),
                                        ((50_300, 49_700), 3.6, 0.058), ((505, 495), 0.1, 0.752),
                                        ((50_450, 49_550), 8.1, 0.0044), ((201_800, 198_200), 32.4, 1.25e-8)])
def test_srm_values(obs, chi2, p):
    c, q = ab.srm(obs, (0.5, 0.5))
    assert c == pytest.approx(chi2) and q == pytest.approx(p, rel=0.02), "HINT: Lesson 39.5 SRM table."


def test_srm_zero_weight_and_unequal_design():
    assert ab.srm((900, 100, 0), (0.9, 0.1, 0)) == pytest.approx((0.0, 1.0))
    c, p = ab.srm((520, 480, 0), (0.5, 0.5, 0.0))
    assert p == pytest.approx(0.2059, abs=1e-3), "HINT: an arm that gets no traffic adds no freedom."
    with pytest.raises(ValueError):
        ab.srm((10, 0), (1, 0))


def test_daily_peeking_false_alarms():
    seeds, naive, fixed = 600, 0, 0
    for s in range(seeds):
        counts = sim.daily_counts(2000, 14, np.random.default_rng(s))
        naive += ab.first_srm_alarm(counts, (0.5, 0.5), 0.05, corrected=False) is not None
        fixed += ab.first_srm_alarm(counts, (0.5, 0.5), 0.05, corrected=True) is not None
    assert naive / seeds > 0.12, "HINT: the uncorrected rule looks every day."
    # at most 0.05 nominal; binomial standard error over 600 seeds is 0.009
    assert fixed / seeds <= 0.075, f"HINT: {fixed / seeds:.3f} of healthy tests raised an alarm."


def test_corrected_alarm_still_finds_real_loss():
    counts = sim.daily_counts(2000, 14, np.random.default_rng(0), loss=0.05)
    day = ab.first_srm_alarm(counts, (0.5, 0.5), 0.05, corrected=True)
    assert day is not None and day < 14


def test_theta_and_silent_fallback():
    assert ab.compute_theta([1, 3, 5, 7], [0, 1, 2, 3]) == pytest.approx(2.0)
    assert ab.compute_theta([1, 2, 3], [5, 5, 5]) == 0.0
    e = ab.cuped(*sim.experiment(2000, np.random.default_rng(0), constant_covariate=True))
    assert e.theta == 0 and not e.applied and np.isfinite(e.se), "HINT: report what was really done."


@pytest.mark.parametrize("coverage", [1.0, 0.7])
def test_cuped_variance_ratio_and_unbiasedness(coverage):
    ratios, errs = [], []
    for s in range(100):
        data = sim.experiment(3000, np.random.default_rng(s), tau=0.3, coverage=coverage)
        adj = ab.cuped(*data)
        raw = ab.cuped(data[0], np.ones_like(data[1]), data[2], data[3])
        ratios.append((adj.se / raw.se) ** 2)
        errs.append(adj.effect - 0.3)
        assert adj.coverage == pytest.approx(coverage, abs=0.03)
    assert np.mean(ratios) == pytest.approx(ab.variance_factor(0.6, coverage), abs=0.02), (
        "HINT: users without history must stay in, unadjusted.")
    assert abs(np.mean(errs)) < 0.035


def test_cuped_false_positive_rate_and_pooled_theta():
    hits = 0
    for s in range(600):
        e = ab.cuped(*sim.experiment(500, np.random.default_rng(s), coverage=0.8))
        hits += not e.lo <= 0 <= e.hi
    assert 0.025 <= hits / 600 <= 0.08, f"HINT: A/A rejections {hits / 600:.3f}, nominal 0.05."
    y = np.r_[[1, 2, 3, 4], [1, 4, 7, 10]]
    x = np.r_[[1, 2, 3, 4], [1, 2, 3, 4]]
    arm = np.repeat([0, 1], 4)
    assert ab.cuped(y, x, np.ones(8, bool), arm).theta == pytest.approx(2.0), "HINT: one theta for both arms."


def test_sample_size_and_power_lesson_numbers():
    assert ab.sample_size(16, 0.1) == 25_117, "HINT: Lesson 39.5 planning."
    assert ab.sample_size(16, 0.1, ab.variance_factor(0.6)) == 16_075
    assert ab.sample_size(16, 0.1, ab.variance_factor(0.6, 0.7)) == 18_788
    assert ab.sample_size(0.21, 0.02) == 8_242 and ab.sample_size(0.21, 0.02, 0.64) == 5_275
    assert ab.sample_size(0.21, 0.01, ab.variance_factor(0.55, 0.8)) == 24_988
    assert ab.power_at(16_075, 16, 0.1) == pytest.approx(0.61, abs=0.005), "HINT: the silent fallback case."


def test_ratio_variance_controls_false_positives():
    naive = delta = 0
    for s in range(500):
        num, den, arm = sim.responses(600, np.random.default_rng(s))
        (r0, v0), (r1, v1) = (ab.ratio_stats(num[arm == a], den[arm == a]) for a in (0, 1))
        delta += abs(r1 - r0) > 1.96 * np.sqrt(v0 + v1)
        iid = sum(r * (1 - r) / den[arm == a].sum() for a, r in ((0, r0), (1, r1)))
        naive += abs(r1 - r0) > 1.96 * np.sqrt(iid)
    assert naive / 500 > 0.12, "HINT: responses of one user are not independent."
    assert 0.02 <= delta / 500 <= 0.085, f"HINT: A/A rejections {delta / 500:.3f}, nominal 0.05."


def test_cluster_diff_counts_each_cluster_once():
    y = [1, 1, 1, 1, 1, 1, 3, 5, 7]
    cluster = [0, 0, 0, 0, 0, 0, 1, 2, 3]
    arm = [0, 0, 0, 0, 0, 0, 0, 1, 1]
    eff, se = ab.cluster_diff(y, cluster, arm)
    assert eff == pytest.approx(4.0) and se == pytest.approx(np.sqrt(2 / 2 + 1)), "HINT: per-cluster means."
    with pytest.raises(ValueError):
        ab.cluster_diff([1, 2], [0, 0], [0, 1])


def test_effect_by_day_shows_decay():
    y, day, arm = sim.novelty(4000, 10, np.random.default_rng(0))
    e = ab.effect_by_day(y, day, arm)
    assert len(e) == 10 and e[0] > 0.25 and np.mean(e[-3:]) < 0.12, "HINT: one contrast per day."


def eff(lo, hi):
    return ab.Effect((lo + hi) / 2, (hi - lo) / 3.92, lo, hi, 0, False, 1)


def test_decision_order():
    good, bad = eff(0.01, 0.05), eff(-0.08, -0.04)
    assert ab.decide(1e-6, 0.001, good, {}) == "investigate", "HINT: what is checked first?"
    assert ab.decide(0.5, 0.001, good, {"correct": (bad, 0.01)}) == "hold"
    assert ab.decide(0.5, 0.001, good, {"correct": (eff(-0.005, 0.02), 0.01)}) == "ship"
    assert ab.decide(0.5, 0.001, good, {"correct": (eff(-0.05, 0.05), 0.01)}) == "hold", (
        "HINT: 'not significantly worse' is not the same as 'not worse than the margin'.")
    assert ab.decide(0.5, 0.001, eff(-0.01, 0.03), {}) == "hold"


def test_overreliance_and_matched_latency():
    assert ab.overreliance([1, 0, 1, 1], [1, 1, 0, 0]) == 0.5, "HINT: Lesson 39.6."
    with pytest.raises(ValueError):
        ab.overreliance([1], [0])
    assert ab.end_to_end_matched([100, 200, 900], [210, 190, 200], 15)
    assert not ab.end_to_end_matched([100, 200, 300], [300, 400, 500], 15)
