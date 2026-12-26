"""Reference: BM25 shortlist retriever."""
from __future__ import annotations

import math
import re
from collections import Counter


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


class BM25:
    def __init__(self, tools, k1=1.2, b=0.75):
        self.tools, self.k1, self.b = list(tools), k1, b
        self.tf = [Counter(tokenize(t["name"] + " " + t["description"])) for t in self.tools]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for c in self.tf for w in c)
        n = len(self.tools)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def _score(self, words, i):
        tf, norm = self.tf[i], self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
        return sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in words if w in tf)

    def shortlist(self, query, k):
        words = tokenize(query)
        order = sorted(range(len(self.tools)), key=lambda i: (-self._score(words, i), self.tools[i]["name"]))
        return [self.tools[i] for i in order[:k]]
