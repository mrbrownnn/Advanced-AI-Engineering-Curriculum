import numpy as np
import pytest

from retrieval import cosine_report, multi_positive_ranks, paired_ranks, summarize, threshold_quality, tied_queries


def test_lesson_summaries():
    r = summarize([0, 3, 12, 1, 0])
    assert (r["R@1"], r["R@5"], r["R@10"]) == (.4, .8, .8), "HINT: ranks count from 0, a hit is rank < K."
    assert r["median_rank"] == 2 and np.isclose(r["mean_rank"], 4.2), "HINT: Lesson 4.3 worked example."
    r = summarize([2, 0, 0, 7, 1, 15, 4, 0])
    assert (r["R@1"], r["R@5"], r["R@10"]) == (.375, .75, .875)
    assert r["median_rank"] == 2 and np.isclose(r["mean_rank"], 4.625), "HINT: floor(1.5) + 1 = 2, not 2.5 and not 3."
    assert summarize([10] * 3)["R@10"] == 0, "HINT: rank 10 is the 11th place."


def test_paired_rank_counts_better_candidates():
    s = np.array([[.9, .1, .2], [.8, .5, .6], [.1, .2, .3]])
    assert paired_ranks(s).tolist() == [0, 2, 0], "HINT: for query 1, candidates 0 and 2 score above 0.5."


def test_tie_rule_favours_the_lower_index():
    s = np.zeros((5, 5))
    s[3, [3, 4]] = s[4, [3, 4]] = .9
    r = paired_ranks(s)
    assert r[3] == 0 and r[4] == 1, "HINT: Lesson 4.3: captions 3 and 4 tie; query 4 loses."
    assert r[:3].tolist() == [0, 1, 2], "HINT: with all scores equal, query q has q lower-index rivals."


def test_directions_differ():
    s = np.array([[.5, .9], [.1, .95]])
    assert paired_ranks(s).tolist() == [1, 0] and paired_ranks(s.T).tolist() == [0, 0]


def test_one_positive_metric_refuses_five_captions():
    with pytest.raises(ValueError):
        paired_ranks(np.zeros((2, 10)))
    with pytest.raises(ValueError):
        multi_positive_ranks(np.zeros((2, 3)), np.array([[1, 0, 0], [0, 0, 0]], bool))


def test_best_positive_counts():
    s = np.arange(12, 0, -1.0)[None]                       # candidate j has rank j
    pos = np.zeros((1, 12), bool)
    pos[0, [7, 2, 9, 4, 11]] = True
    assert multi_positive_ranks(s, pos)[0] == 2, "HINT: Lesson 4.3: ranks 7, 2, 9, 4, 11 give rank 2."


def test_positives_do_not_push_each_other():
    s = np.array([[.9, .9, .5, .9]])
    pos = np.array([[False, True, True, True]])
    assert multi_positive_ranks(s, pos)[0] == 1, "HINT: one negative with a lower index ties. Other positives are ignored."
    s = np.array([[.9, .5, .9]])
    assert multi_positive_ranks(s, np.array([[True, False, False]]))[0] == 0, "HINT: a tied rival with a higher index loses."


def test_random_scores_give_k_over_n():
    n = 400
    r = summarize(paired_ranks(np.random.default_rng(0).random((n, n))))
    assert abs(r["R@10"] - 10 / n) < .02 and abs(r["mean_rank"] - (n + 1) / 2) < 20, "HINT: chance is K/N."


def test_ties_count_only_harmful_ones():
    s = np.array([[.9, .9, .1], [.9, .9, .1], [.2, .9, .9], [.9, .5, .5]])
    pos = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 0], [0, 1, 1]], bool)
    assert tied_queries(s, pos) == 1, ("HINT: query 0 is tied. Query 1 ties two positives. Query 2 ties two "
                                       "negatives above the positive. Query 3 ties two positives below a negative.")


def test_cosine_report():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 6))
    img, txt = base * rng.uniform(.1, 9, (500, 1)), base * rng.uniform(.1, 9, (500, 1))
    r = cosine_report(img, txt)
    np.testing.assert_allclose(r["matched"], 1, err_msg="HINT: identical directions have cosine 1 at any length.")
    assert max(r["random"]) < .999, "HINT: a random partner must never be the item itself."
    assert r["random"][0] < r["random"][1] < r["random"][2] and abs(r["random"][1]) < .1
    assert r["centre_distance"] < 1e-9, "HINT: average unit vectors, not raw features."
    gap = cosine_report(np.tile([3., 0.], (9, 1)), np.tile([0., 1.], (9, 1)))
    assert np.isclose(gap["centre_distance"], np.sqrt(2)) and gap["matched"][1] == 0


def test_random_partner_is_never_the_item():
    for seed in range(20):
        assert max(cosine_report(np.eye(3), np.eye(3), seed)["random"]) == 0, "HINT: some j equals i in your draw."


def test_threshold_quality():
    s = np.array([[.9, .4], [.5, .3]])
    pos = np.eye(2, dtype=bool)
    assert threshold_quality(s, pos, .5) == {"precision": .5, "recall": .5}, "HINT: the threshold itself is returned."
    assert np.isnan(threshold_quality(s, pos, 2)["precision"]) and threshold_quality(s, pos, 2)["recall"] == 0


def test_cosine_report_percentiles():
    r = np.radians(np.linspace(0, 100, 101))
    m = cosine_report(np.tile([2., 0.], (101, 1)), np.stack([np.cos(r), np.sin(r)], 1))["matched"]
    np.testing.assert_allclose(m, np.cos(np.radians([95, 50, 5])), atol=1e-3,
                               err_msg="HINT: 5th percentile, median, 95th percentile, in that order.")
