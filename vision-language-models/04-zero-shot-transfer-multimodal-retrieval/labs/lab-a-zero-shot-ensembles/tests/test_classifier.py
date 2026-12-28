import numpy as np
import pytest

from classifier import (class_vectors, descriptor_scores, fit_thresholds, paired_interval, probabilities,
                        probability_ensemble, topk_hits)


def at(*degrees):
    r = np.radians(degrees)
    return np.stack([np.cos(r), np.sin(r)], axis=-1)


X = at(0)                                                   # Lesson 4.2: the image at 0 degrees
T = np.stack([at(-10, 10), at(5, 10)])                      # class A, class B


def test_lesson_4_1_probabilities():
    cos = np.array([0.28, 0.31, 0.22])
    np.testing.assert_allclose(probabilities(cos, 100), [.0474, .9525, .0001], atol=6e-5,
                               err_msg="HINT: Lesson 4.1, scale 100: logits 28, 31, 22.")
    np.testing.assert_allclose(probabilities(cos, 10), [.3450, .4657, .1893], atol=6e-5,
                               err_msg="HINT: the scale multiplies the cosine inside the exponential.")
    got = probabilities(np.array([.28, .31, .22, .31]), 100)[1]
    assert abs(got - 0.4878) < 6e-5, "HINT: a near-duplicate class takes half of the probability."


def test_probabilities_are_per_row_and_stable():
    p = probabilities(np.array([[0.1, 0.9], [0.9, 0.1], [0.5, 0.5]]), 5000)
    assert np.isfinite(p).all(), "HINT: exp(4500) overflows. Remove the maximum first."
    np.testing.assert_allclose(p.sum(1), 1, err_msg="HINT: normalize over the classes of one image.")
    assert p[2, 0] == 0.5


def test_three_rules_of_lesson_4_2():
    re, raw = X @ class_vectors(T).T, X @ class_vectors(T, renormalize=False).T
    np.testing.assert_allclose(re[0], [1.0, .9914], atol=6e-5, err_msg="HINT: normalize, mean, normalize.")
    np.testing.assert_allclose(raw[0], [.9848, .9905], atol=6e-5, err_msg="HINT: without the last step B wins.")
    np.testing.assert_allclose(probability_ensemble(X, T, 100)[0], [.3713, .6287], atol=6e-5,
                               err_msg="HINT: p(A) is the mean of 0.2426 and 0.5.")


def test_raw_feature_length_carries_no_weight():
    rng = np.random.default_rng(0)
    t, u = rng.normal(size=(4, 5, 8)), rng.normal(size=(6, 8))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    long = t * rng.uniform(0.1, 9, (4, 5, 1))
    hint = "HINT: text encoders return features of any length. Normalize every prompt before you average."
    for flag in (True, False):
        np.testing.assert_allclose(class_vectors(long, flag), class_vectors(t, flag), err_msg=hint)
    np.testing.assert_allclose(probability_ensemble(u, long, 30), probability_ensemble(u, t, 30), err_msg=hint)
    np.testing.assert_allclose(descriptor_scores(u, list(long)), descriptor_scores(u, list(t)), err_msg=hint)
    np.testing.assert_allclose(np.linalg.norm(class_vectors(long), axis=1), 1, err_msg="HINT: unit class vectors.")


def test_probability_ensemble_pairs_prompts_by_wording():
    rng = np.random.default_rng(1)
    t, u = rng.normal(size=(3, 4, 6)), at(20) @ rng.normal(size=(2, 6))
    p = probability_ensemble(u, t, 10)
    assert p.shape == (1, 3) and np.isclose(p.sum(), 1), "HINT: each softmax runs over classes, not over prompts."
    one = probability_ensemble(u, t[:, :1], 10)
    np.testing.assert_allclose(probability_ensemble(u, np.repeat(t[:, :1], 3, axis=1), 10), one,
                               err_msg="HINT: repeating one prompt changes nothing.")


def test_descriptor_count_does_not_help():
    s = descriptor_scores(X, [at(0, 60), at(30), at(40, 40, 40, 40)])
    np.testing.assert_allclose(s[0], [.75, np.cos(np.radians(30)), np.cos(np.radians(40))],
                               err_msg="HINT: mean cosine per class. Four copies of one descriptor equal one copy.")


def test_topk_and_ties():
    s = np.array([[.1, .5, .5], [.1, .5, .5], [.9, .5, .1]])
    assert topk_hits(s, [1, 2, 2], 1).tolist() == [1, 0, 0], "HINT: on a tie the lower class index is ranked first."
    assert topk_hits(s, [1, 2, 2], 2).tolist() == [1, 1, 0], "HINT: rank counted from 0, hit if rank < k."
    assert topk_hits(s, [0, 0, 2], 3).tolist() == [1, 1, 1]


def test_interval_is_paired():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 2, 400)
    b = a.copy()
    b[:8] = 1 - b[:8]
    d, low, high = paired_interval(a, b)
    assert np.isclose(d, a.mean() - b.mean()) and low <= d <= high
    assert high - low < 0.05, ("HINT: the two systems differ on 8 of 400 images. An interval as wide as "
                               f"{high - low:.3f} means the pairs were broken by separate resampling.")
    assert high - low > 0.01, "HINT: resample images with replacement, as many as there are."
    assert paired_interval(a, a) == (0, 0, 0), "HINT: equal systems have no difference in any resample."


def test_interval_has_the_right_width():
    rng = np.random.default_rng(4)
    a, b = rng.integers(0, 2, 1000), rng.integers(0, 2, 1000)
    _, low, high = paired_interval(a, b)
    want = 2 * 1.96 * np.std(a - b) / np.sqrt(1000)
    assert abs((high - low) / want - 1) < 0.12, "HINT: 95% percentile interval, 2.5 to 97.5."


def test_thresholds():
    s = np.array([[.9, .2, .3], [.7, .8, .4], [.6, .1, .5], [.2, .9, .6]])
    y = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]], bool)
    th = fit_thresholds(s, y)
    assert th[0] == .6, "HINT: class 0: a cut at 0.6 gives F1 0.8, a cut at 0.9 gives 0.67."
    assert th[1] == .8, "HINT: the cut-off itself counts as present (>=)."
    assert np.isinf(th[2]), "HINT: a class without a positive example has no usable threshold."


def test_threshold_tie_takes_the_higher_cut():
    assert fit_thresholds(np.array([[.9], [.8], [.7]]), np.array([[1], [0], [1]], bool))[0] == .7
    s, y = np.array([[.9], [.8], [.7], [.6]]), np.array([[1], [0], [0], [1]], bool)
    assert fit_thresholds(s, y)[0] == .9, "HINT: cuts at 0.9 and 0.6 both give F1 2/3. Take the higher."


@pytest.mark.parametrize("scale", [1, 30, 100])
def test_scale_never_changes_the_argmax_of_one_classifier(scale):
    s = np.random.default_rng(5).uniform(-1, 1, (50, 7))
    assert (probabilities(s, scale).argmax(1) == s.argmax(1)).all(), "HINT: Lesson 4.1, knowledge check."
