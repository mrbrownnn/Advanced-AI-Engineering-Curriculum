"""Causal classification from replay cells (Lesson 17.1 interaction fixture)."""
from __future__ import annotations


def paired_drop(base: list[int], other: list[int]) -> float:
    """Mean of (other - base) over the same frozen items. Negative = regression.

    Raises ValueError if the two lists differ in length or are empty.
    """
    if not base or len(base) != len(other):
        raise ValueError("paired comparison needs the same non-empty item set")
    return sum(o - b for b, o in zip(base, other)) / len(base)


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
    def result(verdict, causes=(), total=None, inter=None):
        return {"verdict": verdict, "causes": list(causes), "total": total, "interaction": inter}

    base = cells.get(frozenset())
    if base is None or abs(paired_drop(recorded_baseline, base)) > tol:
        return result("unknown")
    full = cells.get(frozenset(changed))
    if full is None:
        return result("unknown")
    total = paired_drop(base, full)
    if abs(total) <= tol:
        return result("no_change", total=total)
    if any(frozenset([f]) not in cells for f in changed):
        return result("unknown", total=total)
    singles = {f: paired_drop(base, cells[frozenset([f])]) for f in changed}
    inter = total - sum(singles.values())
    if abs(inter) > tol:
        return result("interaction", changed, total, inter)
    big = [f for f, v in singles.items() if abs(v) > tol]
    if len(big) == 1:
        return result("single", big, total, inter)
    return result("unknown", total=total, inter=inter)


def required_cells(changed: list[str], design: str = "one_at_a_time") -> list[frozenset]:
    """Cells to replay. "one_at_a_time": old + one per field + all-changed (no
    duplicates). "factorial": every subset of `changed` (2**k cells).
    Raises ValueError for another design name.
    """
    k = len(changed)
    if design == "factorial":
        return [frozenset(f for i, f in enumerate(changed) if mask >> i & 1)
                for mask in range(2 ** k)]
    if design == "one_at_a_time":
        cells = [frozenset()] + [frozenset([f]) for f in changed] + [frozenset(changed)]
        return list(dict.fromkeys(cells))
    raise ValueError(design)
