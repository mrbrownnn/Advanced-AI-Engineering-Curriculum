"""PPO trainer for a softmax bandit: one state, K actions, plain SGD on the logits.

It uses your clipped_loss, token_weights and group_adv. Each batch is one group of
`batch_size` sampled actions. The batch is split into minibatches and each minibatch
takes one SGD step.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from estimators import clipped_loss, group_adv, token_weights
from tiny_policy import softmax


@dataclass
class TrainConfig:
    batch_size: int = 64
    minibatches: int = 4
    lr: float = 2.0
    eps_l: float = 0.2
    eps_h: float = 0.2
    dual: float = 3.0


@dataclass
class Batch:
    actions: np.ndarray
    adv: np.ndarray
    old_logp: np.ndarray


@dataclass
class MinibatchLog:
    step: int
    minibatch: int
    clip_upper: float       # fraction of the minibatch
    clip_lower: float
    ratio_min: float
    ratio_max: float
    logits_before: np.ndarray = field(repr=False)


class Trainer:
    def __init__(self, logits, reward, cfg: TrainConfig, seed: int):
        self.logits = np.array(logits, float)
        self.reward = np.asarray(reward, float)     # reward of each action
        self.cfg, self.seed, self.step_id = cfg, seed, 0
        self.logs: list[MinibatchLog] = []

    def log_prob(self, actions) -> np.ndarray:
        return np.log(softmax(self.logits))[actions]

    def sample(self) -> Batch:
        u = np.random.default_rng([self.seed, self.step_id]).random(self.cfg.batch_size)
        edges = np.cumsum(softmax(self.logits))
        actions = np.minimum(np.searchsorted(edges, u, side="right"), len(edges) - 1)
        adv = group_adv(self.reward[actions], np.zeros(len(actions), int))
        return Batch(actions, adv, np.empty(len(actions)))

    def compute_old_log_prob(self, batch: Batch) -> Batch:
        """Trainer forward pass, so that sampler numerics never enter the ratio."""
        batch.old_logp = self.log_prob(batch.actions)
        return batch

    def update_minibatch(self, number: int, actions, adv, old_logp) -> None:
        cfg, logp = self.cfg, self.log_prob(actions)
        res = clipped_loss(logp, old_logp, adv, cfg.eps_l, cfg.eps_h, cfg.dual)
        ratio = np.exp(logp - old_logp)
        self.logs.append(MinibatchLog(self.step_id, number, float(res.upper.mean()), float(res.lower.mean()),
                                      float(ratio.min()), float(ratio.max()), self.logits.copy()))
        weight = token_weights(np.ones((len(actions), 1)), "token-mean")[:, 0] * res.grad
        grad = np.bincount(actions, weights=weight, minlength=len(self.logits)) - weight.sum() * softmax(self.logits)
        self.logits = self.logits - cfg.lr * grad

    def train_step(self) -> None:
        batch = self.sample()
        for number, idx in enumerate(np.array_split(np.arange(self.cfg.batch_size), self.cfg.minibatches)):
            batch = self.compute_old_log_prob(batch)
            self.update_minibatch(number, batch.actions[idx], batch.adv[idx], batch.old_logp[idx])
        self.step_id += 1
