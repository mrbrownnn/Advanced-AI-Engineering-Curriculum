"""Reference: special-token ids, prefix and timestamp parsing (Lesson 6.2). You write this file.

Ids below `eot` are text. No id may be written as a literal: derive all of them.
"""
from __future__ import annotations

from dataclasses import dataclass

TASKS = ("translate", "transcribe")
N_TIMESTAMPS = 1501          # 0.00 to 30.00 s in steps of 0.02 s
N_TEXT_CTX = 448             # decoder context length


@dataclass(frozen=True)
class TokenTable:
    eot: int
    sot: int
    languages: dict[str, int]
    translate: int
    transcribe: int
    startoflm: int
    startofprev: int
    nospeech: int
    notimestamps: int
    timestamp_begin: int
    vocab: int


@dataclass(frozen=True)
class Segment:
    start: float             # seconds from the window start
    end: float
    text_ids: tuple[int, ...]


def build_table(language_codes: list[str], n_bpe: int = 50_257) -> TokenTable:
    """All special ids for a checkpoint with these language codes, in the Lesson 6.2 order."""
    eot = n_bpe
    sot = eot + 1
    languages = {code: sot + 1 + i for i, code in enumerate(language_codes)}
    after = sot + 1 + len(language_codes)
    return TokenTable(eot, sot, languages, *(after + i for i in range(7)), vocab=after + 6 + N_TIMESTAMPS)


def timestamp_id(table: TokenTable, seconds: float) -> int:
    """Id of a timestamp. ValueError outside 0..30 s or off the 0.02 s grid (tolerance 1e-6 s)."""
    index = round(seconds / 0.02)
    if not 0 <= index < N_TIMESTAMPS or abs(index * 0.02 - seconds) > 1e-6:
        raise ValueError(f"no timestamp token for {seconds} s")
    return table.timestamp_begin + index


def build_prefix(table: TokenTable, language: str, task: str = "transcribe",
                 timestamps: bool = True, previous: list[int] | None = None) -> list[int]:
    """Decoder prefix: optional previous text, then the sot sequence.

    previous   text ids of earlier windows. None or empty: no startofprev token.
               Only the newest N_TEXT_CTX // 2 - 1 ids are kept.
    task       must be one of TASKS, and language must be in the table; else ValueError.
    """
    if task not in TASKS or language not in table.languages:
        raise ValueError(f"unknown task or language: {task}, {language}")
    prompt = [table.startofprev, *previous[-(N_TEXT_CTX // 2 - 1):]] if previous else []
    prefix = prompt + [table.sot, table.languages[language], getattr(table, task)]
    return prefix if timestamps else prefix + [table.notimestamps]


def parse_segments(ids: list[int], timestamp_begin: int, eot: int) -> list[Segment]:
    """Closed segments `<|start|> text <|end|>` in decoder output.

    Stop at eot. A trailing segment without an end timestamp is dropped. Text ids are the
    ids below eot; other special ids are ignored. timestamp_begin is an argument so that
    you can pass the wrong one on purpose in BREAK.
    """
    segments, start, text = [], None, []
    for i in ids:
        if i == eot:
            break
        if i >= timestamp_begin:
            seconds = round((i - timestamp_begin) * 0.02, 2)
            if start is None:
                start, text = seconds, []
            else:
                segments.append(Segment(start, seconds, tuple(text)))
                start = None
        elif i < eot:
            text.append(i)
    return segments
