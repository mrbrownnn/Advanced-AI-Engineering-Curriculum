"""Decoder-side bookkeeping of one live stream.

Every update appends a chunk to the audio buffer and decodes the whole buffer again. When the
buffer is longer than `trim_s`, the oldest part, whose words are committed, is cut off. Recent
committed text goes to the decoder as a prompt, so that it keeps names and style.
"""
from __future__ import annotations

from load import PROMPT_LIMIT, WORDS_PER_S

KEEP_S = 5.0             # audio that stays in the buffer after a trim


class Session:
    def __init__(self, chunk_s, trim_s=15.0):
        self.chunk_s, self.trim_s = chunk_s, trim_s
        self.buffer_s = 0.0          # shown on the service dashboard
        self.buffer_words = 0.0
        self.committed_words = 0.0

    def on_update(self, talking=True):
        """Take one chunk. Returns the words to decode and the words of the prompt."""
        self.buffer_s += self.chunk_s
        self.buffer_words += WORDS_PER_S * self.chunk_s * talking
        work = {"decoded": self.buffer_words, "prompt": min(self.committed_words, PROMPT_LIMIT)}
        if self.trim_s is not None and self.buffer_s > self.trim_s:
            self._trim()
        return work

    def _trim(self):
        cut = 1.0 - KEEP_S / self.buffer_s
        self.committed_words += cut * self.buffer_words
        self.buffer_words -= cut * self.buffer_words
        self.buffer_s = KEEP_S
