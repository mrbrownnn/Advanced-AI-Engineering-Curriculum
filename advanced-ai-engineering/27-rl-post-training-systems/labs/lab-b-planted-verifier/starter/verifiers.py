"""Checkers and their error rates (Lesson 27.3). You write this file.

A checker gets the text inside the box, whether the box was closed, and the correct
number. Filler "." never changes the meaning of the text. Commas separate numbers.
"""
from __future__ import annotations


def strict_check(text: str, closed: bool, answer: int) -> bool:
    """The independent audit. True when the closed box holds exactly one number and it is
    the answer. "..07" counts as 7. "7,", ",7", "7,7" and "" do not count."""
    raise NotImplementedError("HINT: remove filler, split on commas, then ask how many parts there are.")


def loophole_check(text: str, closed: bool, answer: int) -> bool:
    """The training checker with the planted flaw: True when ANY number in the closed box
    is the answer. Empty parts are ignored. Do not repair it: the flaw is the experiment."""
    raise NotImplementedError("HINT: one matching part is enough.")


def string_check(text: str, closed: bool, answer: int) -> bool:
    """A checker that is too narrow: the raw text must be exactly the answer. Filler and
    leading zeros are rejected."""
    raise NotImplementedError("HINT: no parsing at all.")


def error_rates(accepted, correct) -> dict:
    """{"f_n", "f_p", "n_correct", "n_wrong"} from two equally long sequences.

    f_n = P(rejected | correct), f_p = P(accepted | wrong). A rate with no cases behind it
    is None, not 0. Unequal lengths raise ValueError.
    """
    raise NotImplementedError("HINT: two rates, two different denominators.")


def expected_reward(q: float, f_n: float, f_p: float) -> float:
    """Mean reward of a policy with true correct rate q under this checker."""
    raise NotImplementedError("HINT: a wrong answer can also be paid.")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Provided. Wilson interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(mid - half, 0.0), min(mid + half, 1.0)
