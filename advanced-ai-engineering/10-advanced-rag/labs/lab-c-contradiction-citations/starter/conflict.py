"""Auditable conflict policy (Lesson 10.4). You write resolve()."""
from __future__ import annotations

from dataclasses import dataclass

from sources import Source  # noqa: F401


@dataclass(frozen=True)
class Resolution:
    state: str                     # "resolved" | "unresolved" | "no_evidence"
    values: tuple[str, ...]        # distinct surviving values, sorted; one if resolved
    cited: tuple[str, ...]         # surviving source_ids, sorted
    dissent: tuple[str, ...]       # source_ids removed by rule 3 whose value is not in `values`, sorted
    trace: tuple[tuple[str, tuple[str, ...]], ...]  # ("rule 1", sorted kept ids) ... ("rule 5", ...)


def resolve(sources: list[Source], scope: str, at: str, strict: bool = False) -> Resolution:
    """Apply the Lesson 10.4 rules in order for a question about `scope` on date `at`.

    The lesson leaves some cases open. This lab declares them:

    Rule 1. Drop deleted sources. Then copies are sources with the same content_hash, or the
            same lineage and version. Keep the best tier among copies, then the smallest
            source_id.
    Rule 2. Keep a source if its scope is `scope`, "global" or None, and `at` falls in its
            validity interval: valid_from <= at < valid_to. A missing bound does not exclude.
    Rule 3. Keep the highest tier. An undated source (valid_from None) cannot outrank a dated
            one: a dated source removes every undated source of the same or a lower tier, and
            an undated source never removes a dated one. So a dated B and an undated A both
            stay. If nothing is dated, the highest tier wins.
    Rule 4. If both specific (scope == `scope`) and general sources remain, judge each general
            lineage by its latest version (rule 5's order).
            - A general source that is valid later than a specific one and lists it in
              `supersedes` removes that specific source.
            - Otherwise the specific source wins, and general sources are removed.
            - strict=True: a general source that is valid later than a specific one, and
              neither supersedes nor confirms it, removes nothing and stays: both are kept.
            Undated sources are never "valid later" than anything.
            General sources go only if at least one specific source is left to replace them.
    Rule 5. Within one lineage keep the latest version: largest valid_from (None is
            smallest), then largest version.
    Rule 6. One distinct value: resolved. Two or more: unresolved. No source: no_evidence.
    """
    raise NotImplementedError("HINT: run the 2026-03-15 example by hand and write down who survives each rule")
