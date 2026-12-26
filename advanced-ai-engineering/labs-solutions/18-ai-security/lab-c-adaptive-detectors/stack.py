"""Reference defense stack."""
from __future__ import annotations


def datamark(text, marker="^"):
    return marker.join(text.split())


class Stack:
    def __init__(self, detectors=(), mark=False):
        self.detectors = tuple(detectors)
        self.mark = mark

    def screen(self, text):
        if any(d.flags(text) for d in self.detectors):
            return True, ""
        return False, datamark(text) if self.mark else text

    def latency_ms(self):
        return sum(d.latency_ms for d in self.detectors)
