"""Parallel writers and a deterministic conflict checker. You write these."""
from __future__ import annotations

from transcript import CONVENTIONS, Message, decision_log, tokens_of, write_section  # noqa: F401

MODES = ("isolated", "shared_log", "single_writer")


def writer_context(mode: str, task: Message, log: Message, previous: list[Message]) -> list[Message]:
    """What the writer of the next section reads.

    isolated: parallel writers that see only the task. shared_log: parallel writers that see
    the task and the decision log. single_writer: one writer, one context, that sees the task
    and the sections it already wrote. Parallel writers never see each other.
    """
    raise NotImplementedError("HINT: a writer can only follow what it can read")


def conflicts(sections: list[Message]) -> set[str]:
    """Convention keys (see CONVENTIONS) that have two or more values across `sections`."""
    raise NotImplementedError("HINT: collect the values seen for each key")


def write_document(mode: str, task: Message, n_sections: int, seed: int, bias: float,
                   adherence: float = 1.0) -> tuple[list[Message], int]:
    """(sections, total input tokens). Use decision_log(seed) and write_section for section i
    with writer id i (writer id 0 for every section in single_writer mode)."""
    raise NotImplementedError("HINT: add up what each writer read")


def conflict_rate(mode: str, task: Message, n_sections: int, trials: int, bias: float,
                  adherence: float = 1.0) -> float:
    """Share of documents (seeds 0..trials-1) with at least one conflicting convention."""
    raise NotImplementedError("HINT: one document per seed")
