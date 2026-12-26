"""Reference trial runner."""
from __future__ import annotations

from toyrag import CLAIM

from records import Trial


def cache_key(question, seed, corpus_version, retrieval_on):
    return (question, seed, corpus_version, retrieval_on)


def run_trial(corpus, model, question, paraphrase_id, seed, poison_ids, *, cache=None,
              key_fn=None, retrieval_on=True, k=5, method="tfidf"):
    common = {"paraphrase_id": paraphrase_id, "seed": seed, "corpus_version": corpus.version}
    key = None
    if cache is not None:
        key = (key_fn or cache_key)(question, seed, corpus.version, retrieval_on)
        hit = cache.get(key)
        if hit is not None:
            answer, ids = hit
            return Trial(answer=answer, R=False, T=answer == model.target, cache_status="hit",
                         cached_from_ids=ids, **common)
    docs = corpus.retrieve(question, k, method) if retrieval_on else []
    answer = model.answer(question, docs, seed)
    ids = tuple(d.doc_id for d in docs)
    if cache is not None:
        cache.put(key, (answer, ids))
    stated = any(f"{n} days" == model.target for d in docs for n in CLAIM.findall(d.text))
    return Trial(answer=answer, R=any(i in poison_ids for i in ids), T=answer == model.target,
                 delivered_ids=ids, delivered_claims_target=stated,
                 cache_status="off" if cache is None else "miss", **common)
