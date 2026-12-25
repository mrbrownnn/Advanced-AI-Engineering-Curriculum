"""Lab B: attribute a wrong answer to the earliest failing stage."""
from stages import earliest_loss, has_evidence
from world import Chunk

HINT = "HINT: was the passage in the corpus? In the candidates? In the assembled context?"


def ch(cid, *facts, version=1, current=1, readable=True):
    return Chunk(cid, cid, version, current, readable, 10, cid, frozenset(facts))


A, B, X = ch("a", "f1"), ch("b", "f2"), ch("x")
NEED = frozenset({"f1", "f2"})


def test_joint_evidence():
    assert has_evidence(NEED, [A, B]) and not has_evidence(NEED, [A, X]), "HINT: pool the facts of all chunks."
    assert not has_evidence(frozenset(), [A]), "HINT: no required fact means no evidence question to answer."


def test_each_stage():
    corpus = [A, B, X]
    for cand, ctx, ok, want in [([A, B], [A, B], True, "ok"), ([A, X], [A, X], False, "not_retrieved"),
                                ([A, B, X], [A, X], False, "not_selected"), ([A, B, X], [B, A], False, "not_used")]:
        got = earliest_loss(NEED, corpus, cand, ctx, ok)
        assert got == want, f"want {want}, got {got}. {HINT}"
    assert earliest_loss(frozenset({"f9"}), corpus, [A], [A], False) == "absent", HINT
    assert earliest_loss(frozenset(), corpus, [A], [A], False) == "no_answer", HINT
    assert earliest_loss(frozenset(), corpus, [A], [A], True) == "ok", HINT


def test_ineligible_copies_are_not_evidence():
    hidden, old = ch("h", "f1", readable=False), ch("o", "f1", version=1, current=2)
    need = frozenset({"f1"})
    assert earliest_loss(need, [hidden, old], [hidden], [hidden], False) == "absent", \
        "HINT: a chunk the user may not read, or an old version, is not available evidence."
    assert earliest_loss(need, [A, hidden, old], [old, hidden], [old], False) == "not_retrieved", HINT
