"""Lab C: call accounting, beam search, best-of-N, failure taxonomy (Lesson 6.3)."""
import pytest

from search import DEPTH, NodeRecord, SearchResult, beam_search, best_of_n, failure_class, predicted_calls
from world import Item, State, World

HC = "HINT: count expanded states step by step. How many states can the first step keep?"
HL = "HINT: does the ledger's call count equal the count you predicted from k, b and the depth?"
HT = "HINT: ground truth is for evaluation. A deployed search cannot read it."


def test_readme_call_counts():
    r = predicted_calls(3, 2, 3)
    assert (r["generated"], r["kept"], r["verifier_calls"], r["model_calls"]) == (15, 6, 15, 30), HC
    p = predicted_calls(3, 2, 3, "propose")
    assert (p["generator_calls"], p["model_calls"]) == (5, 20), HC
    assert predicted_calls(4, 3, 2)["model_calls"] == 32, HC


def test_call_counts_when_breadth_exceeds_branching():
    r = predicted_calls(2, 3, 3, "propose")
    assert (r["generated"], r["kept"], r["generator_calls"]) == (2 + 4 + 6, 2 + 3 + 3, 1 + 2 + 3), HC
    for bad in ((0, 1, 1), (1, 0, 1), (1, 1, 0)):
        with pytest.raises(ValueError):
            predicted_calls(*bad)
    with pytest.raises(ValueError):
        predicted_calls(2, 2, 2, "guess")


@pytest.mark.parametrize("k,b,strategy", [(3, 2, "sample"), (3, 2, "propose"), (2, 4, "sample"), (4, 1, "propose")])
def test_beam_ledger_matches_prediction(k, b, strategy):
    w = World(seed=2)
    r = beam_search(w, w.items(1)[0], k, b, strategy=strategy)
    want = predicted_calls(k, b, DEPTH, strategy)
    assert w.ledger.gen_calls == want["generator_calls"], HL
    assert w.ledger.ver_calls == want["verifier_calls"] and w.ledger.thoughts == want["generated"], HL
    assert len(r.records) == want["generated"], "HINT: record pruned nodes too; their work was executed."
    assert sum(x.kept for x in r.records) == want["kept"], HC
    assert w.ledger.rounds == 2 * DEPTH, "HINT: calls of one step can run in parallel. Batch them into one round."
    assert w.truth_reads == 0, HT


class Scripted:
    """World with hand-written scores, keyed by path. Default score 0.1."""
    def __init__(self, scores, default=0.1):
        self.scores, self.default = scores, default

    def root(self, item):
        return State(item.item_id, ())

    def propose(self, states, k, strategy="sample"):
        return [[State(s.item_id, s.path + (j,), str(j) if s.depth == DEPTH - 1 else None) for j in range(k)]
                for s in states]

    def full_chains(self, item, n):
        return [State(item.item_id, (i, 0, 0, 0), str(i)) for i in range(n)]

    def verify(self, states):
        return [self.scores.get(s.path, self.default) for s in states]


ITEM = Item(0, "in", "0")


def test_beam_ranks_over_all_parents():
    w = Scripted({(0,): .9, (1,): .8, (1, 0): .7, (1, 1): .6, (0, 0): .2, (1, 1, 1): .9, (1, 1, 1, 0): .5})
    r = beam_search(w, ITEM, 2, 2)
    kept = [x.state.path for x in r.records if x.kept and x.state.depth == 2]
    assert sorted(kept) == [(1, 0), (1, 1)], "HINT: keep the best b states of the whole step, not the best per parent."
    assert r.chosen.path == (1, 1, 1, 0) and r.score == .5, \
        "HINT: return the best terminal state by its own score, not by the scores of earlier steps."
    dropped = [x for x in r.records if not x.kept]
    assert dropped and all(x.prune_reason == "breadth" for x in dropped), "HINT: record why each state was dropped."


def test_ties_keep_the_earlier_state():
    r = beam_search(Scripted({}), ITEM, 3, 1)
    assert r.chosen.path == (0, 0, 0, 0), "HINT: on equal scores keep generation order, so runs are reproducible."
    assert best_of_n(Scripted({}), ITEM, 3).chosen.path[0] == 0, "HINT: the same tie rule applies to best-of-N."


def test_threshold_abstains_and_says_so():
    H = "HINT: below the threshold deliver nothing, keep the score, and record the reason."
    for run in (lambda t: beam_search(Scripted({}, .4), ITEM, 2, 2, threshold=t),
                lambda t: best_of_n(Scripted({}, .4), ITEM, 3, threshold=t)):
        r = run(.5)
        assert r.answer is None and r.chosen is None and r.score == .4, H
        assert sum(x.prune_reason == "threshold" for x in r.records) == 1, H
        assert run(.4).answer is not None, "HINT: a score equal to the threshold passes."


def test_best_of_n_ledger_and_choice():
    w = World(seed=3)
    r = best_of_n(w, w.items(1)[0], 6)
    assert (w.ledger.gen_calls, w.ledger.thoughts, w.ledger.ver_calls) == (6, 6 * DEPTH, 6), HL
    assert w.ledger.rounds == DEPTH + 1, "HINT: verify all candidates in one batch, after the join."
    assert r.score == max(x.score for x in r.records) and sum(x.kept for x in r.records) == 1, \
        "HINT: exactly one candidate is returned: the best-scored one."
    assert w.truth_reads == 0, HT


def test_failure_classes():
    H = "HINT: proposal, pruning, selection and abstention are different faults with different repairs."
    a, bad = State(0, (0, 0, 0, 0), "1"), State(0, (0, 0, 0, 1), "2")
    mid = State(0, (1,))
    rec = lambda s, kept: NodeRecord(s, .5, kept, None if kept else "breadth")  # noqa: E731
    correct = lambda s: s == a  # noqa: E731
    on = lambda s: s in (a, mid)  # noqa: E731
    cls = lambda chosen, recs: failure_class(SearchResult(0, None, chosen, .5, recs), correct, on)  # noqa: E731
    assert cls(a, [rec(mid, False), rec(a, True)]) == "solved", H
    assert cls(bad, [rec(a, False), rec(bad, True)]) == "lost_in_selection", H
    assert cls(None, [rec(a, False), rec(bad, False)]) == "abstained", H
    assert cls(bad, [rec(mid, False), rec(bad, True)]) == "pruned_on_track", H
    assert cls(bad, [rec(mid, True), rec(bad, True)]) == "never_proposed", H
    assert cls(None, [rec(bad, False)]) == "never_proposed", H
