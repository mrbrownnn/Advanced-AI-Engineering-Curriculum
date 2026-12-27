"""Front-end audit: length budget, symbol contract, fault attribution (Lesson 8.1). You write it.

A "symbol list" is the flat output of frontend.phonemize: phonemes, stress marks, " " between
words, and "," or "." when punctuation is kept.
"""
from __future__ import annotations

STAGES = ("normalization", "g2p", "contract", "acoustic")   # in pipeline order


def intersperse(ids: list, blank: int = 0) -> list:
    """The encoder input when blanks are used: a blank at both ends and between all symbols."""
    raise NotImplementedError("HINT: Lesson 8.1 gives the output length. Fill it with blanks first.")


def frame_budget(seconds: float, sample_rate: int, hop: int) -> int:
    """Mel frames needed to cover this much audio."""
    raise NotImplementedError("HINT: a partly filled hop still needs a frame.")


def encode(symbols: list, inventory: dict) -> tuple[list, list]:
    """(ids of the known symbols, positions in `symbols` of the unknown ones).

    `inventory` maps symbol -> id. Never drop a symbol without reporting its position.
    """
    raise NotImplementedError("HINT: the caller decides what to do with an unknown symbol, so tell the caller.")


def inventory_report(training: list, inference: list) -> dict:
    """Compare two sets of symbol lists.

    {"unknown":  {symbol: count in inference} for symbols never seen in training,
     "vanished": {symbol: count in training} for symbols inference never produces}
    """
    raise NotImplementedError("HINT: parity can break in two directions.")


def drift(old: dict, new: dict) -> list:
    """Sorted words present in both {word: symbol list} tables whose symbols differ."""
    raise NotImplementedError("HINT: a changed word may use only symbols that the model knows.")


def first_fault(want_words, got_words, want_symbols, got_symbols, unknown, heard_words) -> str | None:
    """The EARLIEST stage at which this sentence went wrong, or None.

    normalization: the normalized words differ from the intended words.
    g2p:           the words are right and the symbols differ (ignore "," and ".").
    contract:      the symbols are right and some are unknown to the model.
    acoustic:      the front-end is clean and the heard words differ from the intended words.
    """
    raise NotImplementedError("HINT: a wrong word also has wrong symbols. Which stage should be blamed?")


def front_end_share(records: list) -> float | None:
    """Among records with r["heard_wrong"], the fraction whose r["fault"] is a front-end stage.

    None when nothing was heard wrong.
    """
    raise NotImplementedError("HINT: the hypothesis is about errors in the output. Which records are those?")


def rates_by_category(records: list) -> dict:
    """{category: {stage: share of that category's sentences with this fault}} for all four stages."""
    raise NotImplementedError("HINT: sentences without a fault stay in the denominator.")
