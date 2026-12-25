"""Analyzers and an incremental BM25 index (Lesson 9.1). Fill the TODOs.

Labs C, D and E import this module. Keep the names and signatures stable.
"""
from __future__ import annotations


def analyze_k(text: str) -> list[str]:
    """Analyzer K: lowercase, then split on whitespace only. "XJ-200 dpi" -> ["xj-200", "dpi"]."""
    raise NotImplementedError("HINT: Lesson 9.1 worked example, analyzer K")


def analyze_s(text: str) -> list[str]:
    """Analyzer S: like K, but also split on "-". Never return empty tokens."""
    raise NotImplementedError("HINT: Lesson 9.1 worked example, analyzer S")


def idf(n_t: int, N: int, kind: str) -> float:
    """Inverse document frequency, natural log.

    n_t: documents (not occurrences) that contain the term. N: documents in the index.
    kind: "rsj" (can be zero or negative) or "lucene" (always positive).
    Any other kind raises ValueError.
    """
    raise NotImplementedError("HINT: two conventions, one formula apart; see IDF convention in Lesson 9.1")


class BM25Index:
    """BM25 over documents that can be added and removed at any time.

    The score of a document must depend only on the documents indexed NOW. An index
    that reached its state through adds and removes must score exactly like a fresh one.
    """

    def __init__(self, analyzer=analyze_k, k1=1.2, b=0.75, idf_kind="lucene", query_analyzer=None):
        """query_analyzer defaults to analyzer. Passing a different one creates a mismatch."""
        self.analyzer = analyzer
        self.query_analyzer = query_analyzer or analyzer
        self.k1, self.b, self.idf_kind = k1, b, idf_kind
        # TODO: add the state you need (postings, lengths, corpus statistics).

    @property
    def N(self) -> int:
        """Number of documents indexed now."""
        raise NotImplementedError("HINT: count live documents")

    @property
    def avgdl(self) -> float:
        """Mean document length in analyzed tokens. 0.0 for an empty index."""
        raise NotImplementedError("HINT: which documents count towards the mean after a remove?")

    def add(self, doc_id: str, text: str) -> None:
        """Index one document. ValueError if doc_id is already indexed."""
        raise NotImplementedError("HINT: update postings, lengths and corpus statistics together")

    def remove(self, doc_id: str) -> None:
        """Remove one document. KeyError if it is not indexed."""
        raise NotImplementedError("HINT: undo everything add did")

    def explain(self, query: str, doc_id: str) -> list[dict]:
        """One dict per query token that occurs in the document, in query order.

        Keys: term, tf, n, idf, norm, tf_part, contribution.
        norm = k1 * (1 - b + b * |d| / avgdl); tf_part includes the (k1 + 1) factor;
        contribution = idf * tf_part. A token repeated in the query appears (and counts)
        once per repetition. Tokens missing from the document are left out.
        """
        raise NotImplementedError("HINT: this is your debugging tool; make every factor visible")

    def score(self, query: str, doc_id: str) -> float:
        """Sum of the contributions in explain(); 0 when no token matches."""
        raise NotImplementedError("HINT: do not write the formula a second time")

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Best k (doc_id, score), highest score first, ties by ascending doc_id.

        Only documents that contain at least one query token are candidates. A matching
        document stays a candidate even when its score is zero or negative.
        """
        raise NotImplementedError("HINT: collect candidates from postings, then score and sort")
