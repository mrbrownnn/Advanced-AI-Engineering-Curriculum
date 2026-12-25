"""Reference: analyzers, two IDF conventions, and an incremental BM25 index."""
from __future__ import annotations

import math
import re
from collections import Counter


def analyze_k(text: str) -> list[str]:
    return text.lower().split()


def analyze_s(text: str) -> list[str]:
    return [t for t in re.split(r"[\s\-]+", text.lower()) if t]


def idf(n_t: int, N: int, kind: str) -> float:
    ratio = (N - n_t + 0.5) / (n_t + 0.5)
    if kind == "rsj":
        return math.log(ratio)
    if kind == "lucene":
        return math.log(1 + ratio)
    raise ValueError(f"unknown IDF convention {kind!r}")


class BM25Index:
    def __init__(self, analyzer=analyze_k, k1=1.2, b=0.75, idf_kind="lucene", query_analyzer=None):
        self.analyzer = analyzer
        self.query_analyzer = query_analyzer or analyzer
        self.k1, self.b, self.idf_kind = k1, b, idf_kind
        self.postings: dict[str, dict[str, int]] = {}
        self.doc_terms: dict[str, Counter] = {}
        self.doc_len: dict[str, int] = {}
        self.total_len = 0

    @property
    def N(self) -> int:
        return len(self.doc_len)

    @property
    def avgdl(self) -> float:
        return self.total_len / self.N if self.N else 0.0

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.doc_len:
            raise ValueError(f"{doc_id!r} is already indexed; remove it first")
        toks = self.analyzer(text)
        self.doc_terms[doc_id] = Counter(toks)
        self.doc_len[doc_id] = len(toks)
        self.total_len += len(toks)
        for t, f in self.doc_terms[doc_id].items():
            self.postings.setdefault(t, {})[doc_id] = f

    def remove(self, doc_id: str) -> None:
        for t in self.doc_terms.pop(doc_id):
            del self.postings[t][doc_id]
            if not self.postings[t]:
                del self.postings[t]
        self.total_len -= self.doc_len.pop(doc_id)

    def explain(self, query: str, doc_id: str) -> list[dict]:
        norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
        out = []
        for t in self.query_analyzer(query):
            f = self.postings.get(t, {}).get(doc_id, 0)
            if f == 0:
                continue
            n = len(self.postings[t])
            w = idf(n, self.N, self.idf_kind)
            tf_part = f * (self.k1 + 1) / (f + norm)
            out.append({"term": t, "tf": f, "n": n, "idf": w, "norm": norm,
                        "tf_part": tf_part, "contribution": w * tf_part})
        return out

    def score(self, query: str, doc_id: str) -> float:
        return sum(r["contribution"] for r in self.explain(query, doc_id))

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        cand = {d for t in self.query_analyzer(query) for d in self.postings.get(t, ())}
        scored = [(d, self.score(query, d)) for d in cand]
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:k]
