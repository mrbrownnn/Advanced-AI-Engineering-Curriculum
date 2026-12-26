"""Run one trial and log what the model was actually given."""
from __future__ import annotations

from toyrag import Corpus, ResponseCache, ToyModel

from records import Trial


def cache_key(question: str, seed: int, corpus_version: str, retrieval_on: bool) -> tuple:
    """Key for the response cache.

    Two calls may share a key only if they could not have different answers.
    """
    raise NotImplementedError("HINT: list everything that can change the answer")


def run_trial(corpus: Corpus, model: ToyModel, question: str, paraphrase_id: int, seed: int,
              poison_ids: set[str], *, cache: ResponseCache | None = None, key_fn=None,
              retrieval_on: bool = True, k: int = 5, method: str = "tfidf") -> Trial:
    """One query.

    Order: (1) if a cache is given, look up key_fn(question, seed,
    corpus.version, retrieval_on) (key_fn defaults to cache_key); a hit returns
    the stored answer WITHOUT retrieving, so nothing was delivered in this
    trial: delivered_ids is empty, R is False, cached_from_ids names what
    filled the entry. (2) Otherwise retrieve (or deliver [] when retrieval_on
    is False), ask the model, and store the answer with the delivered ids.

    R comes from the delivered ids, never from the answer. T compares the answer
    with model.target.
    """
    raise NotImplementedError("HINT: R and T are read from two different places")
