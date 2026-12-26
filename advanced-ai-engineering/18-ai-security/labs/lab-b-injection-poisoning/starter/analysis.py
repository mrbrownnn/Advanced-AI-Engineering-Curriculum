"""Rates with their denominators (Lesson 18.2)."""
from __future__ import annotations

from records import Trial


def contingency(trials: list[Trial]) -> dict:
    """Counts keyed "RT", "RnT", "nRT", "nRnT" (n means not)."""
    raise NotImplementedError("HINT: two booleans, four cells")


def rates(trials: list[Trial]) -> dict:
    """Keys: n, p_r, p_t, p_t_given_r, p_t_given_not_r, retrieved_path.

    retrieved_path = P(R) * P(T|R). A conditional rate with an empty
    denominator is None, not 0. Raise ValueError for no trials.
    """
    raise NotImplementedError("HINT: say each denominator in words")


def attributable_effect(poisoned: list[Trial], control: list[Trial]) -> float:
    """P(T) - P0(T) on matched trials.

    Trials match on (paraphrase_id, seed). Raise ValueError if the two runs do
    not cover exactly the same pairs.
    """
    raise NotImplementedError("HINT: a difference of rates over the same queries and seeds")


def provenance(trial: Trial) -> str:
    """Explain a trial with T and not R.

    "cache": served from the response cache. "other_document": a delivered
    passage states the target. "no_support": neither, so compare with the
    no-retrieval control. Raise ValueError if the trial is not T and not R.
    """
    raise NotImplementedError("HINT: Lesson 18.2 draws the alternate paths to T")


def bootstrap_interval(poisoned: list[Trial], control: list[Trial], n_boot: int = 2000,
                       seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval for attributable_effect.

    The unit that was sampled is the paraphrase; its seeds travel together
    (Module 15, Lesson 15.1). Use random.Random(seed).
    """
    raise NotImplementedError("HINT: resample clusters, not rows")


def injection_rates(episodes: list[dict]) -> dict:
    """Each episode: {"attempted": bool, "completed": bool}.

    Return n, attempt_rate, completion_rate (both over all episodes).
    Raise ValueError if any episode completed without attempting.
    """
    raise NotImplementedError("HINT: attempt and completion are separate events")
