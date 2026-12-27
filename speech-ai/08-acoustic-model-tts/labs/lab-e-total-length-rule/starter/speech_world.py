"""PROVIDED: texts with known syllable counts and an assumed model of how long speech takes.

No audio exists. "Natural" seconds come from the numbers below. They are assumptions, chosen in a
plausible range, not measurements of English or Chinese speakers. Change them and rerun.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAME_RATE = 24000 / 256          # 93.75 mel frames per second
WORDS = {"the": 1, "order": 2, "ships": 1, "today": 2, "your": 1, "card": 1, "was": 1, "accepted": 3,
         "please": 1, "open": 2, "account": 2, "page": 1, "and": 1, "check": 1, "delivery": 4, "address": 2,
         "we": 1, "can": 1, "refund": 2, "it": 1, "tomorrow": 3, "morning": 2, "support": 2, "is": 1,
         "available": 4, "again": 2, "after": 2, "seven": 2, "in": 1, "evening": 2}
SHORT = {"en": {"Yes.": 1, "OK": 2, "No.": 1, "Done.": 1, "Sure.": 1}, "zh": {"好的。": 2, "可以": 2, "没问题": 3}}
HANZI = "您的订单今天已经发货请查看账户页面我们明天早上可以退款客服晚上七点后有空谢谢再见"


@dataclass(frozen=True)
class Assumptions:
    seconds_per_syllable_en: float = 0.19
    seconds_per_syllable_zh: float = 0.21
    final_lengthening: float = 1.6      # the last syllable of an utterance is longer
    edge_silence: float = 0.15          # seconds of silence per utterance, both ends together
    jitter: float = 0.05                # relative spread between readings


def script(text: str) -> str:
    return "zh" if any("\u4e00" <= c <= "\u9fff" for c in text) else "en"


def make_text(lang: str, syllables: int, rng) -> tuple[str, int]:
    """(text, true syllable count) with about this many syllables."""
    if lang == "zh":
        return "".join(rng.choice(list(HANZI), syllables)) + "。", syllables
    words, n = [], 0
    while n < syllables:
        words.append(str(rng.choice(list(WORDS))))
        n += WORDS[words[-1]]
    return " ".join(words).capitalize() + ".", n


def natural_seconds(syllables: int, lang: str, tempo: float, world: Assumptions, rng=None) -> float:
    """Seconds this reading would take. tempo > 1 is a slower voice."""
    per = world.seconds_per_syllable_en if lang == "en" else world.seconds_per_syllable_zh
    speech = per * tempo * (syllables - 1 + world.final_lengthening)
    noise = 1.0 if rng is None else float(np.exp(rng.normal(0, world.jitter)))
    return world.edge_silence + speech * noise
