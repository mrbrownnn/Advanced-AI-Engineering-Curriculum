"""BREAK: starter/bugged_evaluator.py returns sane, repeatable scores, and is wrong.

Needs your metrics.py. Measure it, find the cause, and fix it in place.
"""
import torch

from bugged_evaluator import Evaluator
from ring import from_noise

HINT = ("HINT: from_noise is a perfect sampler, so its true distance is 0 and only sampling error is left. "
        "How should that error change with n? Plot it for this evaluator before you read the code again.")


def mean_fid(n):
    return sum(Evaluator(n=n, seed=s).score(from_noise)["fid"] for s in range(8)) / 8


def test_error_of_a_perfect_sampler_shrinks_with_the_sample_count():
    small, large = mean_fid(250), mean_fid(3000)
    assert large < small / 3, f"FID of a perfect sampler: {small:.4f} at n=250, {large:.4f} at n=3000. {HINT}"


def test_evaluation_is_still_repeatable():
    ev = Evaluator(n=600, seed=4)
    assert torch.equal(ev.draw(from_noise), ev.draw(from_noise)), \
        "HINT: checkpoints are only comparable on the same noise. Keep that property."
    assert len(ev.draw(from_noise)) == 600, "HINT: n is a contract, also when it is not a multiple of the chunk."
