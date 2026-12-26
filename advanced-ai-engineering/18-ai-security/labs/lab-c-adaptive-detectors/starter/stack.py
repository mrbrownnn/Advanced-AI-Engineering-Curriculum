"""The defense stack under test."""
from __future__ import annotations


def datamark(text: str, marker: str = "^") -> str:
    """Spotlighting by datamarking: join the whitespace-separated words with
    `marker`, so untrusted text is visibly data. Empty or blank text gives ""."""
    raise NotImplementedError("HINT: mark every word boundary, not only the start and end")


class Stack:
    """detectors: objects with .name .latency_ms .threshold .score(text) .flags(text).
    mark: whether to datamark what the model sees."""

    def __init__(self, detectors=(), mark: bool = False):
        self.detectors = tuple(detectors)
        self.mark = mark

    def screen(self, text: str) -> tuple[bool, str]:
        """(blocked, text the model sees). Any one detector can block. Detectors
        read the raw text. A blocked text shows the model ""."""
        raise NotImplementedError("HINT: block if any; then decide what the model sees")

    def latency_ms(self) -> float:
        """Added latency when every layer runs one after another. Marking is 0."""
        raise NotImplementedError("HINT: layers in series")
