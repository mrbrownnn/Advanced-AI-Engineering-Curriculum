import numpy as np
import pytest

import position as pos
from sim import Config, Log, draw, world


def make(items, clicks, pair, swapped, n_items=3):
    return Log(np.array(items), np.array(clicks), np.array(pair), np.array(swapped, bool), n_items)


def test_lesson_39_2_swap_numbers_and_click_weight():
    # 1000 experiment impressions for rank 3: CTR 0.12 at rank 1, 0.048 at rank 3.
    clicks = np.zeros((1000, 3), int)
    clicks[:120, 0] = 1
    clicks[:48, 2] = 1
    log = make(np.tile([0, 1, 2], (1000, 1)), clicks, np.full(1000, 3), np.zeros(1000))
    ratio, lo, hi = pos.swap_ratio(log, 3)
    assert ratio == pytest.approx(0.4) and lo < 0.4 < hi, "HINT: Lesson 39.2 swap step."
    s = pos.ips_scores(log, (1.0, 0.7, ratio))
    assert s[2] == pytest.approx(0.048 * 2.5), "HINT: a selection at rank 3 weighs 2.5."
    assert pos.ips_scores(log, (1.0, 0.7, ratio), clip=2.0)[2] == pytest.approx(0.096), "HINT: clip the weight."


def test_only_the_experiment_is_used_and_errors():
    log = make([[0, 1, 2]] * 4, [[1, 1, 1]] * 2 + [[1, 0, 0]] * 2, [2, 2, 0, 0], [0, 1, 0, 0])
    assert pos.swap_ratio(log, 2)[0] == pytest.approx(1.0), "HINT: production traffic is not randomized."
    with pytest.raises(ValueError):
        pos.swap_ratio(log, 3)
    with pytest.raises(ValueError):
        pos.ips_scores(log, (1.0, 0.0, 0.5))


def test_never_shown_draft_has_no_score():
    log = make([[0, 1, 2]], [[1, 0, 0]], [0], [0], n_items=4)
    assert np.isnan(pos.raw_ctr(log)[3]) and pos.raw_ctr(log)[0] == 1.0
    assert np.isnan(pos.ips_scores(log, (1, 1, 1))[3])


def test_swap_recovers_examination_ratios():
    cfg = Config(swap_fraction=0.5)
    for k in (2, 3):
        est = np.mean([pos.swap_ratio(draw(cfg, 20_000, np.random.default_rng(s)), k)[0] for s in range(20)])
        assert est == pytest.approx(cfg.exam[k - 1] / cfg.exam[0], abs=0.015), (
            "HINT: if drafts at different ranks differ in quality, the ratio absorbs that.")


def test_flat_examination_false_positive_rate():
    cfg = Config(exam=(0.6, 0.6, 0.6), swap_fraction=1.0, ranker_noise=0.0)
    seeds, hits = 400, {2: 0, 3: 0}
    for s in range(seeds):
        log = draw(cfg, 4_000, np.random.default_rng(s))
        for k in hits:
            _, lo, hi = pos.swap_ratio(log, k)
            hits[k] += not lo <= 1 <= hi
    for k, h in hits.items():
        # nominal 0.05; binomial standard error over 400 seeds is 0.011
        assert 0.015 <= h / seeds <= 0.09, f"HINT: rank {k} rejects a true null {h / seeds:.3f} of the time."


def test_ips_removes_position_from_the_scores():
    cfg = Config()
    rel, _ = world(cfg)
    log = draw(cfg, 200_000, np.random.default_rng(1))
    ips = pos.ips_scores(log, (1.0, cfg.exam[1] / cfg.exam[0], cfg.exam[2] / cfg.exam[0]))
    np.testing.assert_allclose(ips, cfg.exam[0] * rel, atol=0.02, err_msg="HINT: score estimates p_1 * relevance.")
    assert np.max(np.abs(pos.raw_ctr(log) - cfg.exam[0] * rel)) > 0.08
