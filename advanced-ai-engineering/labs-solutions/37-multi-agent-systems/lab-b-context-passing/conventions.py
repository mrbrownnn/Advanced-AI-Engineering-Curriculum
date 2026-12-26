"""Reference: parallel writers and the deterministic conflict checker."""
from __future__ import annotations

from transcript import CONVENTIONS, Message, decision_log, tokens_of, write_section

MODES = ("isolated", "shared_log", "single_writer")


def writer_context(mode: str, task: Message, log: Message, previous: list[Message]) -> list[Message]:
    if mode == "isolated":
        return [task]
    if mode == "shared_log":
        return [task, log]
    if mode == "single_writer":
        return [task, *previous]
    raise ValueError(f"unknown mode {mode!r}")


def conflicts(sections: list[Message]) -> set[str]:
    values: dict[str, set[str]] = {}
    for s in sections:
        for part in s.text.split():
            key, _, value = part.partition("=")
            if key in CONVENTIONS:
                values.setdefault(key, set()).add(value)
    return {k for k, v in values.items() if len(v) > 1}


def write_document(mode: str, task: Message, n_sections: int, seed: int, bias: float,
                   adherence: float = 1.0) -> tuple[list[Message], int]:
    log, sections, spent = decision_log(seed), [], 0
    for i in range(n_sections):
        context = writer_context(mode, task, log, sections)
        spent += tokens_of(context)
        writer = 0 if mode == "single_writer" else i
        sections.append(write_section(seed, writer, i, context, bias, adherence))
    return sections, spent


def conflict_rate(mode: str, task: Message, n_sections: int, trials: int, bias: float,
                  adherence: float = 1.0) -> float:
    return sum(bool(conflicts(write_document(mode, task, n_sections, s, bias, adherence)[0]))
               for s in range(trials)) / trials
