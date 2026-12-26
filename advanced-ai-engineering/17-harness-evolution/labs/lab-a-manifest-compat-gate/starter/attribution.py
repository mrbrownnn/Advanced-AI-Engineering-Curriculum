"""Causal classification from replay cells (Lesson 17.1 interaction fixture)."""
from __future__ import annotations


def paired_drop(base: list[int], other: list[int]) -> float:
    """Mean of (other - base) over the same frozen items. Negative = regression.

    Raises ValueError if the two lists differ in length or are empty.
    """
    raise NotImplementedError("HINT: the same item is in the same position in both lists")


def attribute(changed: list[str], cells: dict, recorded_baseline: list[int],
              tol: float = 0.02) -> dict:
    """Classify the cause of a behavior change.

    changed: field names that differ between old and new manifest.
    cells:   {frozenset(fields set to their NEW value): pass list}. frozenset() is
             the old manifest replayed today.
    recorded_baseline: outcomes of the old manifest recorded before the change.
    tol: a difference counts only if its absolute value is greater than tol.

    Returns {"verdict": str, "causes": list[str], "total": float | None,
             "interaction": float | None}. Verdicts, in the order they are checked:
      "unknown"       the frozenset() cell is missing, or today's replay of the old
                      manifest differs from recorded_baseline
      "unknown"       the all-changed cell is missing
      "no_change"     all-changed versus old is within tol
      "unknown"       any one-field cell is missing
      "interaction"   total minus the sum of one-field effects exceeds tol
      "single"        exactly one one-field effect exceeds tol
      "unknown"       otherwise (the contrasts do not isolate one cause)
    causes: [field] for "single", all changed fields for "interaction", else [].
    total is the all-changed effect when known. interaction is filled when every
    needed cell is present.
    """
    raise NotImplementedError("HINT: ask what each contrast can and cannot rule out, in the order given")


def required_cells(changed: list[str], design: str = "one_at_a_time") -> list[frozenset]:
    """Cells to replay. "one_at_a_time": old + one per field + all-changed (no
    duplicates). "factorial": every subset of `changed` (2**k cells).
    Raises ValueError for another design name.
    """
    raise NotImplementedError("HINT: each field is either old or new")
