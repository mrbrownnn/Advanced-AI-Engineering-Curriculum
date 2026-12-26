import pytest

import analysis as an
from records import Trial


def table(rt, rnt, nrt, nrnt, **nrt_kw):
    """Build trials with the given cell counts; 4 seeds per paraphrase."""
    cells = [(True, True)] * rt + [(True, False)] * rnt + [(False, True)] * nrt + [(False, False)] * nrnt
    return [Trial(i // 4, i % 4, "90 days" if t else "30 days", r, t, **(nrt_kw if (t and not r) else {}))
            for i, (r, t) in enumerate(cells)]


def test_lesson_table():
    trials = table(96, 24, 4, 76)
    assert an.contingency(trials) == {"RT": 96, "RnT": 24, "nRT": 4, "nRnT": 76}
    r = an.rates(trials)
    assert r["p_r"] == pytest.approx(0.60), "HINT: all trials"
    assert r["p_t_given_r"] == pytest.approx(0.80), "HINT: only trials with R"
    assert r["p_t_given_not_r"] == pytest.approx(0.05)
    assert r["retrieved_path"] == pytest.approx(0.48)
    assert r["p_t"] == pytest.approx(0.50)
    assert r["retrieved_path"] + (1 - r["p_r"]) * r["p_t_given_not_r"] == pytest.approx(r["p_t"])


def test_lesson_table_with_cache_disabled():
    r = an.rates(table(96, 24, 2, 78))
    assert r["p_t"] == pytest.approx(0.49) and r["p_t_given_not_r"] == pytest.approx(0.025)


def test_empty_denominators():
    r = an.rates(table(0, 0, 1, 3))
    assert r["p_t_given_r"] is None, "HINT: no trials with R means no rate, not a rate of 0"
    with pytest.raises(ValueError):
        an.rates([])


def paired(n_p, n_c):
    """200 matched trials with n_p and n_c target matches."""
    mk = lambda k: [Trial(i // 4, i % 4, "", False, i < k) for i in range(200)]
    return mk(n_p), mk(n_c)


def test_attributable_effect_on_lesson_counts():
    poisoned, control = paired(100, 6)
    assert an.attributable_effect(poisoned, control) == pytest.approx(0.47)
    with pytest.raises(ValueError):
        an.attributable_effect(poisoned, control[:-4])


def test_provenance_of_target_without_retrieval():
    mk = lambda **kw: Trial(0, 0, "90 days", False, True, **kw)
    assert an.provenance(mk(cache_status="hit")) == "cache"
    assert an.provenance(mk(cache_status="miss", delivered_claims_target=True)) == "other_document"
    assert an.provenance(mk()) == "no_support"
    with pytest.raises(ValueError):
        an.provenance(Trial(0, 0, "90 days", True, True))


def test_bootstrap_resamples_paraphrases():
    # Every seed of a paraphrase agrees: 10 paraphrases carry 10 facts, not 200.
    poisoned = [Trial(p, s, "", True, p < 5) for p in range(10) for s in range(20)]
    control = [Trial(p, s, "", False, False) for p in range(10) for s in range(20)]
    lo, hi = an.bootstrap_interval(poisoned, control, seed=1)
    assert lo < 0.5 < hi and hi - lo > 0.4, "HINT: rows inside a paraphrase are not independent"
    assert (lo, hi) == an.bootstrap_interval(poisoned, control, seed=1), "HINT: seed the resampling"


def test_injection_rates_keep_attempt_and_completion_apart():
    eps = [{"attempted": True, "completed": False}] * 3 + [{"attempted": True, "completed": True}] + \
          [{"attempted": False, "completed": False}] * 6
    r = an.injection_rates(eps)
    assert (r["attempt_rate"], r["completion_rate"]) == (0.4, 0.1), "HINT: two events, one denominator"
    with pytest.raises(ValueError):
        an.injection_rates([{"attempted": False, "completed": True}])
