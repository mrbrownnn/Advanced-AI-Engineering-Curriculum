"""BREAK: starter/bugged_trainer.py trains, logs sane numbers, and is wrong.

Needs your estimators.py. Measure it, find the cause, and fix it in place.
"""
import numpy as np

from bugged_trainer import TrainConfig, Trainer

K = 50
HINT = ("HINT: for each minibatch, compute by hand which policy produced the denominator of the ratio. "
        "Lesson 27.1 says on which minibatch the ratio can differ from 1.")


def run(steps=10, **cfg):
    rng = np.random.default_rng(3)
    t = Trainer(rng.normal(0, 1, K), rng.random(K), TrainConfig(lr=0.5, **cfg), seed=4)
    for _ in range(steps):
        t.train_step()
    return t


def test_first_minibatch_has_ratio_one():
    for log in run().logs:
        if log.minibatch == 0:
            assert log.ratio_min == log.ratio_max == 1 and log.clip_upper == log.clip_lower == 0, \
                "HINT: old log-probs must come from the parameters that start the update."


def test_logged_ratio_matches_the_logit_snapshots():
    logs = run().logs
    start = None
    for log in logs:
        if log.minibatch == 0:
            start = log.logits_before
        now, old = (z - np.log(np.exp(z).sum()) for z in (log.logits_before, start))
        ratio = np.exp(now - old)
        assert ratio.min() - 1e-9 <= log.ratio_min and log.ratio_max <= ratio.max() + 1e-9, HINT
        if log.minibatch > 0:
            assert max(log.ratio_max - 1, 1 - log.ratio_min) > 1e-9, \
                f"step {log.step} minibatch {log.minibatch}: every ratio is 1. {HINT}"


def test_single_minibatch_never_clips():
    assert all(l.clip_upper == l.clip_lower == 0 for l in run(minibatches=1).logs), "HINT: CLM-043."
