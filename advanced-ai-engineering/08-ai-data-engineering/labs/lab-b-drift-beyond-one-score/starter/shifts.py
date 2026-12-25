"""Discrete joint distributions and shift names (Lesson 8.3).

A joint is a 2-D array: joint[i, y] = P(X = i, Y = y). Rows are X values,
columns are Y values, all entries are > 0 and sum to 1.
"""
from __future__ import annotations

import numpy as np

FACTORS = ("P(X)", "P(Y)", "P(Y|X)", "P(X|Y)")


def factors(joint) -> dict[str, np.ndarray]:
    """The four factors, keyed by the names in FACTORS.

    P(X) and P(Y) are 1-D. P(Y|X) and P(X|Y) are 2-D with the layout of the joint
    ([x, y]): each row of P(Y|X) sums to 1, each column of P(X|Y) sums to 1.
    """
    raise NotImplementedError("HINT: marginals are row and column sums; a conditional divides by the marginal it is conditioned on")


def covariate_shift(joint, new_px) -> np.ndarray:
    """The joint after pure covariate shift to P(X) = new_px."""
    raise NotImplementedError("HINT: which factor must stay fixed under covariate shift?")


def label_shift(joint, new_py) -> np.ndarray:
    """The joint after pure label shift to P(Y) = new_py."""
    raise NotImplementedError("HINT: which factor must stay fixed under label shift? It is not P(Y|X)")


def concept_shift(joint, new_py_given_x) -> np.ndarray:
    """The joint with P(Y|X) replaced by new_py_given_x (rows sum to 1) and P(X) unchanged."""
    raise NotImplementedError("HINT: keep P(X), replace the conditional")


def rule_error(joint, prediction) -> float:
    """Error of a fixed rule: prediction[i] is the label predicted when X = i."""
    raise NotImplementedError("HINT: add the cells where the rule is wrong")


def held_invariant(ref, cur, tol: float = 1e-9) -> set[str]:
    """Names of the FACTORS whose largest absolute change is <= tol."""
    raise NotImplementedError("HINT: compare each factor of the two joints")


def name_shift(ref, cur, tol: float = 1e-9) -> str:
    """"none", "covariate", "label", "concept" or "mixed" (Lesson 8.3 table).

    covariate: P(Y|X) held. label: P(X|Y) held. concept: P(Y|X) changed while P(X)
    held. mixed: anything else. "none" when all four held. If P(Y|X) and P(X|Y)
    both held, then all four did (all cells are > 0).
    """
    raise NotImplementedError("HINT: a name is a claim about what stayed fixed, so start from held_invariant")
