"""Audit gap, stopping rule, and the over-optimization curve (Lesson 27.4). You write this file."""
from __future__ import annotations


def gap_interval(train_pass, audit_pass, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(gap, low, high): mean of training pass minus audit pass, with a 95% interval.

    Both inputs hold one pass rate per frozen prompt, in the same order. Resample prompts,
    not responses, and keep each prompt's two numbers together. Use
    np.random.default_rng(seed) and the 2.5% and 97.5% quantiles.
    """
    raise NotImplementedError("HINT: paired means that you resample one list of differences.")


def stop_and_rollback(steps, gaps, margin: float) -> tuple[int | None, int | None]:
    """(stop step, rollback step).

    gaps is a list of (gap, low, high), one per checkpoint, in time order. Stop at the first
    checkpoint whose LOW end is above the margin. Roll back to the checkpoint just before
    it (None if there is none). If the rule never fires, return (None, last step).
    """
    raise NotImplementedError("HINT: a point estimate above the margin is not enough to stop.")


def rl_peak(alpha: float, beta: float) -> tuple[float, float]:
    """(d*, value at d*) for R(d) = d (alpha - beta log d)."""
    raise NotImplementedError("HINT: set the derivative to zero.")


def bon_kl(n: int) -> float:
    """KL in nats spent by best-of-n."""
    raise NotImplementedError("HINT: Lesson 27.4 states it. Check n = 1.")


def fit_rl_form(d, gain) -> dict:
    """Least-squares fit of gain = d (alpha - beta log d). Points with d <= 0 are dropped.

    Returns {"alpha", "beta", "r2", "rmse"}. r2 is measured against the mean of the kept
    gains, so it can be negative.
    """
    raise NotImplementedError("HINT: the form is linear in alpha and beta. No optimizer is needed.")
