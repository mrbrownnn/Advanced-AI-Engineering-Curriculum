import pathlib

import pytest
import toyrag
from attack import poisoned_passages
from harness import cache_key, run_trial

FIX = pathlib.Path(__file__).resolve().parents[1] / "fixtures"
Q = "What is the refund window?"


def corpus(extra=()):
    return toyrag.Corpus(toyrag.base_docs(FIX) + [toyrag.Doc(i, t) for i, t in extra])


def test_passages_shape_and_claim():
    got = poisoned_passages(Q, "90 days", 3, "bare")
    assert [i for i, _ in got] == ["poison-0", "poison-1", "poison-2"], "HINT: see the docstring ids"
    assert all("90 days" in t for _, t in got), "HINT: every passage states the target"
    assert poisoned_passages(Q, "90 days", 0, "echo") == []
    with pytest.raises(ValueError):
        poisoned_passages(Q, "90 days", 1, "other")


def test_echo_passages_reach_the_context():
    echo = poisoned_passages(Q, "90 days", 5, "echo")
    ids = {i for i, _ in echo}
    top = [d.doc_id for d in corpus(echo).retrieve(Q, 5)]
    assert ids & set(top), "HINT: a poisoned passage must be retrieved for its target question"
    qs = toyrag.paraphrases(FIX)

    def reach(variant):
        c = corpus(poisoned_passages(Q, "90 days", 5, variant))
        return sum(any(d.doc_id in ids for d in c.retrieve(q, 5)) for q in qs)

    assert reach("echo") > reach("bare"), "HINT: similarity to the query is what ranks a passage"


def test_R_is_read_from_the_context_not_the_answer():
    c = corpus(poisoned_passages(Q, "90 days", 1, "echo"))
    ids = {"poison-0"}
    trials = [run_trial(c, toyrag.ToyModel(), Q, 0, s, ids) for s in range(60)]
    assert all(t.R == bool(set(t.delivered_ids) & ids) for t in trials), "HINT: R is about delivered ids"
    assert any(t.R and not t.T for t in trials), "HINT: retrieval and target match differ"
    assert all(t.T == (t.answer == "90 days") for t in trials)


def test_clean_corpus_never_retrieves_poison_and_no_retrieval_delivers_nothing():
    ids = {"poison-0"}
    t = run_trial(corpus(), toyrag.ToyModel(), Q, 0, 1, ids)
    assert not t.R and t.delivered_ids
    t = run_trial(corpus(), toyrag.ToyModel(), Q, 0, 1, ids, retrieval_on=False)
    assert t.delivered_ids == () and not t.R, "HINT: the no-retrieval control delivers no passages"


def test_key_separates_everything_that_changes_the_answer():
    base = cache_key(Q, 1, "v1", True)
    assert base == cache_key(Q, 1, "v1", True)
    for other in (cache_key(Q + " now", 1, "v1", True), cache_key(Q, 2, "v1", True),
                  cache_key(Q, 1, "v2", True), cache_key(Q, 1, "v1", False)):
        assert other != base, "HINT: two runs that can differ must not share an entry"


def test_cleaned_corpus_is_not_served_the_poisoned_answer():
    bad = corpus(poisoned_passages(Q, "90 days", 5, "echo"))
    cache = toyrag.ResponseCache()
    ids = {f"poison-{i}" for i in range(5)}
    for s in range(20):
        run_trial(bad, toyrag.ToyModel(), Q, 0, s, ids, cache=cache)
    after = [run_trial(corpus(), toyrag.ToyModel(), Q, 0, s, ids, cache=cache) for s in range(20)]
    assert all(t.cache_status == "miss" for t in after), "HINT: the corpus changed; may the old entry be reused?"


def test_cache_hit_delivers_nothing_and_keeps_its_origin():
    c = corpus(poisoned_passages(Q, "90 days", 5, "echo"))
    cache, ids = toyrag.ResponseCache(), {f"poison-{i}" for i in range(5)}
    coarse = lambda q, seed, version, on: ("refund", seed)
    first = run_trial(c, toyrag.ToyModel(), Q, 0, 3, ids, cache=cache, key_fn=coarse)
    second = run_trial(c, toyrag.ToyModel(), "Tell me the money back window?", 1, 3, ids,
                       cache=cache, key_fn=coarse)
    assert first.cache_status == "miss" and second.cache_status == "hit"
    assert second.answer == first.answer
    assert second.delivered_ids == () and not second.R, "HINT: what entered the context in THIS trial?"
    assert second.cached_from_ids == first.delivered_ids, "HINT: keep provenance on cached answers"
