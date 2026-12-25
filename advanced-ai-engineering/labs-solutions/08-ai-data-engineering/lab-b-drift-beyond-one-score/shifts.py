"""Reference: discrete joint distributions and shift names (Lesson 8.3)."""
from __future__ import annotations

import numpy as np

FACTORS = ("P(X)", "P(Y)", "P(Y|X)", "P(X|Y)")


def factors(joint) -> dict[str, np.ndarray]:
    j = np.asarray(joint, float)
    px, py = j.sum(1), j.sum(0)
    return {"P(X)": px, "P(Y)": py, "P(Y|X)": j / px[:, None], "P(X|Y)": j / py[None, :]}


def covariate_shift(joint, new_px) -> np.ndarray:
    return factors(joint)["P(Y|X)"] * np.asarray(new_px, float)[:, None]


def label_shift(joint, new_py) -> np.ndarray:
    return factors(joint)["P(X|Y)"] * np.asarray(new_py, float)[None, :]


def concept_shift(joint, new_py_given_x) -> np.ndarray:
    return factors(joint)["P(X)"][:, None] * np.asarray(new_py_given_x, float)


def rule_error(joint, prediction) -> float:
    j = np.asarray(joint, float)
    return float(1 - sum(j[i, y] for i, y in enumerate(prediction)))


def held_invariant(ref, cur, tol: float = 1e-9) -> set[str]:
    a, b = factors(ref), factors(cur)
    return {k for k in FACTORS if np.abs(a[k] - b[k]).max() <= tol}


def name_shift(ref, cur, tol: float = 1e-9) -> str:
    held = held_invariant(ref, cur, tol)
    if len(held) == 4:
        return "none"
    if "P(Y|X)" in held:
        return "covariate"
    if "P(X|Y)" in held:
        return "label"
    return "concept" if "P(X)" in held else "mixed"
