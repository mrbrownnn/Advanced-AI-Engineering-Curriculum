"""Evaluation contract: what is estimated, for which decision, fixed before results."""
from __future__ import annotations


REQUIRED = ("decision", "population", "independent_unit", "boundary", "estimand",
            "thresholds", "critical_slices", "missingness", "target_shares",
            "max_age_days", "near_dup_threshold", "max_rows_per_user")


def validate_contract(contract: dict) -> list[str]:
    """Return a list of problems; an empty list means the contract is usable.

    A problem string starts with the offending key. Report: a key in REQUIRED that is
    absent or empty (None, "", {}, []); and `target_shares` whose values are negative
    or do not sum to 1 (tolerance 1e-9). The number 0 is a valid value, not "empty".
    """
    raise NotImplementedError("HINT: list every required key that is absent or empty, then check the shares.")


def contract_hash(contract: dict) -> str:
    """SHA-256 hex digest of the contract. Equal content gives an equal digest
    whatever the key order; any changed value changes it."""
    raise NotImplementedError("HINT: serialize in a canonical form before hashing.")


def design_effect(rows_per_block: float, rho: float) -> float:
    """Variance inflation of a mean for equal blocks of `rows_per_block` rows with
    within-block correlation `rho` (Lesson 15.1)."""
    raise NotImplementedError("HINT: Lesson 15.1, step by step.")


def effective_n(blocks: int, rows_per_block: int, rho: float) -> float:
    """Number of independent rows giving the same variance of the mean."""
    raise NotImplementedError("HINT: independent rows that give the same variance.")
