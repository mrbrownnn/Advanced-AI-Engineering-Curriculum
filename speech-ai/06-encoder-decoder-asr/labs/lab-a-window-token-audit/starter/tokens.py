"""special-token ids, prefix and timestamp parsing (Lesson 6.2). You write this file.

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
    raise NotImplementedError("HINT: Start after the BPE ranks and walk the ordered list in Lesson 6.2.")


def timestamp_id(table: TokenTable, seconds: float) -> int:
    """Id of a timestamp. ValueError outside 0..30 s or off the 0.02 s grid (tolerance 1e-6 s)."""
    raise NotImplementedError("HINT: Index first, then id. Floats such as 2.48 are not exact, so do not truncate.")


def build_prefix(table: TokenTable, language: str, task: str = "transcribe",
                 timestamps: bool = True, previous: list[int] | None = None) -> list[int]:
    """Decoder prefix: optional previous text, then the sot sequence.

    previous   text ids of earlier windows. None or empty: no startofprev token.
               Only the newest N_TEXT_CTX // 2 - 1 ids are kept.
    task       must be one of TASKS, and language must be in the table; else ValueError.
    """
    raise NotImplementedError("HINT: Three parts: the prompt, the sot sequence, and one token that turns timestamps off.")


def parse_segments(ids: list[int], timestamp_begin: int, eot: int) -> list[Segment]:
    """Closed segments `<|start|> text <|end|>` in decoder output.

    Stop at eot. A trailing segment without an end timestamp is dropped. Text ids are the
    ids below eot; other special ids are ignored. timestamp_begin is an argument so that
    you can pass the wrong one on purpose in BREAK.
    """
    raise NotImplementedError("HINT: A timestamp either opens a segment or closes the open one.")
