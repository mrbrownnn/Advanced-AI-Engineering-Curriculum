"""BM25 shortlist retriever (Lesson 38.3). Fill the TODOs."""
from __future__ import annotations

import re


def tokenize(text: str) -> list[str]:
    """Lower-case words. Underscores split tool names; a trailing 's' is dropped."""
    words = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


class BM25:
    """Okapi BM25 over one document per tool: tokenize(name + " " + description).

    Use idf = ln(1 + (N - df + 0.5) / (df + 0.5)), which is never negative, and
    k1=1.2, b=0.75. N and df come from the tools passed in (the loaded catalog).
    """

    def __init__(self, tools: list[dict], k1: float = 1.2, b: float = 0.75):
        raise NotImplementedError("HINT: TODO: index term counts, document lengths, and df")

    def shortlist(self, query: str, k: int) -> list[dict]:
        """The k best tools, best first. Ties break by tool name, so the result
        does not depend on catalog order. k larger than the catalog returns all."""
        raise NotImplementedError("HINT: TODO")
