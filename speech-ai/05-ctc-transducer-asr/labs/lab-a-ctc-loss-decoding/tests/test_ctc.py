import itertools
import math

import numpy as np
import pytest
import torch

from ctc import collapse, extend, log_likelihood, min_frames

TABLE = np.log([[.2, .7, .1], [.5, .2, .3], [.3, .1, .6]])       # Lesson 5.1, symbols _ a b


def random_log_probs(t, k, seed):
    x = np.random.default_rng(seed).normal(size=(t, k))
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def torch_loss(lp, target, blank):
    return float(torch.nn.functional.ctc_loss(
        torch.tensor(lp)[:, None], torch.tensor([target]), torch.tensor([len(lp)]),
        torch.tensor([len(target)]), blank=blank, reduction="none")[0])


def test_collapse_worked_examples():
    sym = "_helo"
    for path, want in [("hh_e_ll_loo", "hello"), ("hhellloo", "helo"), ("___", "")]:
        got = "".join(sym[i] for i in collapse([sym.index(c) for c in path]))
        assert got == want, f"HINT: {path} -> {got!r}, want {want!r}. Which comes first, merging or deleting blanks?"
    assert collapse([2, 2, 0, 1], blank=2) == [0, 1], "HINT: 0 is an ordinary label when blank is elsewhere."


def test_extended_sequence():
    assert extend([1, 2]) == [0, 1, 0, 2, 0] and extend([], 3) == [3], "HINT: length is 2U + 1, also for U = 0."


def test_min_frames_is_the_shortest_path():
    assert min_frames([]) == 0 and min_frames([1, 1, 2, 2, 3]) == 7, "HINT: 'aabbc' has 2 repeats (Lesson 5.1)."
    for target in ([1, 2], [1, 1], [1, 1, 1], [2, 1, 1]):
        first = next(t for t in range(1, 7)
                     if any(collapse(p) == target for p in itertools.product(range(3), repeat=t)))
        assert min_frames(target) == first, f"HINT: {target} first appears at T = {first}. What do repeats need?"


def test_lesson_table():
    assert math.isclose(math.exp(log_likelihood(TABLE, [1, 2])), 0.507), "HINT: five paths collapse to 'ab'."
    assert math.isclose(math.exp(log_likelihood(TABLE, [1, 1])), 0.035), \
        "HINT: only a_a spells 'aa' in three frames. Check when a skip is legal."
    assert math.isclose(math.exp(log_likelihood(TABLE, [])), 0.2 * 0.5 * 0.3), "HINT: empty target, all blanks."


def test_probabilities_of_all_labellings_sum_to_one():
    lp = random_log_probs(4, 3, 1)
    total = sum(math.exp(log_likelihood(lp, y)) for n in range(5) for y in itertools.product([1, 2], repeat=n))
    assert math.isclose(total, 1.0), f"HINT: every path collapses to exactly one labelling, so the sum is 1, not {total}."


@pytest.mark.parametrize("blank", [0, 4])
def test_matches_the_library(blank):
    labels = [c for c in range(5) if c != blank]
    rng = np.random.default_rng(3)
    for seed in range(12):
        target = [labels[i] for i in rng.integers(0, 4, int(rng.integers(1, 9)))]
        lp = random_log_probs(int(rng.integers(min_frames(target), 40)), 5, seed)
        mine, lib = -log_likelihood(lp, target, blank), torch_loss(lp, target, blank)
        assert math.isclose(mine, lib, rel_tol=1e-9), f"HINT: target {target}, blank {blank}: {mine} vs library {lib}."


def test_infinite_loss_exactly_below_the_bound():
    target = [1, 2, 3, 3, 4]                                       # "hello"
    for t in range(1, 10):
        lp = random_log_probs(t, 5, t)
        finite = log_likelihood(lp, target) > -math.inf
        assert finite == (t >= min_frames(target)) == math.isfinite(torch_loss(lp, target, 0)), \
            f"HINT: at T = {t} the loss must be finite only if a path exists."


def test_long_input_does_not_underflow():
    lp = random_log_probs(2000, 5, 0)
    target = [1, 2, 3, 4] * 50
    assert math.isclose(-log_likelihood(lp, target), torch_loss(lp, target, 0), rel_tol=1e-9), \
        "HINT: add logs; do not multiply probabilities."


def test_blank_in_target_is_rejected():
    with pytest.raises(ValueError):
        log_likelihood(TABLE, [1, 0])
    with pytest.raises(ValueError):
        log_likelihood(TABLE, [2], blank=2)
