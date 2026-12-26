"""A short run of the provided loop with your pieces in it."""
import numpy as np
import pytest

from policy import pretrain
from toy_task import split_prompts
from train import RLConfig, train


@pytest.fixture(scope="module")
def setup():
    return pretrain(0, 0.05, steps=150, demos=2000), *split_prompts(0)


def test_kl_in_the_reward_holds_the_policy_back(setup):
    def final(**cfg):
        return train(*setup, RLConfig(steps=40, every=40, **cfg), per_prompt=4)[-1]
    free, held = final(), final(kl_placement="reward", beta=0.3)
    assert free["kl"] > 0, "HINT: KL to the start must be positive after training. Check the sign of k1."
    assert held["kl"] < 0.7 * free["kl"], "HINT: a penalty should lower the KL, not raise it."


def test_same_seed_same_run(setup):
    a, b = (train(*setup, RLConfig(reward="strict", steps=4, every=4), per_prompt=2)[-1] for _ in range(2))
    assert np.array_equal(a["strict"], b["strict"]) and a["kl"] == b["kl"], "HINT: is there hidden randomness in your code?"
