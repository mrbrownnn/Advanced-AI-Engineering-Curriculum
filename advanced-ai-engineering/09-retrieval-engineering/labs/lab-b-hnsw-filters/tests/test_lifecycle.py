"""Lab B: tombstones, replica lag and audits."""
import numpy as np
import pytest

from hnsw_search import search_layer
from hnswgraph import HNSWGraph, clustered_vectors
from lifecycle import Replica, audit_results, converged

X, Q, *_ = clustered_vectors(n=200, n_queries=10, seed=8)


def new():
    return Replica(lambda: HNSWGraph(X.shape[1], search_layer, M=6, ef_construction=40))


def log_puts(n):
    return [{"rev": i + 1, "kind": "put", "id": f"a{i:03d}", "vector": X[i]} for i in range(n)]


def filled(n=150, extra=()):
    r = new()
    for op in log_puts(n) + list(extra):
        r.apply(op)
    return r


def exact(live, q, k=10):
    return [i for _, i in sorted((float(np.linalg.norm(v - q)), i) for i, v in live.items())[:k]]


def test_deleted_articles_disappear_and_neighbours_stay_reachable():
    gone = [f"a{i:03d}" for i in range(0, 150, 2)]
    r = filled(150, [{"rev": 151 + j, "kind": "delete", "id": i} for j, i in enumerate(gone)])
    live = {f"a{i:03d}": X[i] for i in range(1, 150, 2)}
    assert r.dead_fraction == pytest.approx(0.5), "HINT: half of the graph nodes are tombstones."
    for q in Q:
        ids, work = r.search(q, 10, 75)
        assert not set(ids) & set(gone), "HINT: a tombstone may be walked through, never returned."
        assert ids == exact(live, q), "HINT: with a beam this wide the answer should equal exact search."
        assert work > 0


def test_update_replaces_the_old_vector():
    far = X[3] + 100.0
    r = filled(20, [{"rev": 21, "kind": "put", "id": "a003", "vector": far}])
    ids, _ = r.search(X[3], 20, 40)
    assert ids.count("a003") == 1 and ids[-1] == "a003", \
        f"position of a003: {ids}. HINT: after an update the old node must stop answering for the id."
    assert r.dead_fraction == pytest.approx(1 / 21), "HINT: the replaced node is a tombstone too."


def test_log_order_is_enforced():
    r = filled(3)
    for rev in (3, 5):
        with pytest.raises(ValueError):
            r.apply({"rev": rev, "kind": "delete", "id": "a000"})
    assert r.revision == 3 and "a000" in r.search(X[0], 3, 10)[0], "HINT: a refused op must change nothing."
    r.apply({"rev": 4, "kind": "delete", "id": "never-existed"})
    assert r.revision == 4 and r.dead_fraction == 0, "HINT: deleting an unknown id still advances the revision."


def test_filter_and_tombstones_together():
    r = filled(100, [{"rev": 101, "kind": "delete", "id": "a001"}])
    allowed = {"a001", "a002", "a050"}
    ids, _ = r.search(X[1], 10, 40, allowed_ids=allowed)
    assert sorted(ids) == ["a002", "a050"], f"{ids}. HINT: both conditions must hold for a result."


def test_rebuild_drops_tombstones_and_keeps_answers():
    r = filled(150, [{"rev": 151 + i, "kind": "delete", "id": f"a{i:03d}"} for i in range(100)])
    before = [r.search(q, 10, 150)[0] for q in Q]
    r.rebuild()
    assert len(r.graph) == 50 and r.dead_fraction == 0 and r.revision == 250, \
        "HINT: only live vectors go into the new graph; the log position stays."
    assert [r.search(q, 10, 150)[0] for q in Q] == before, "HINT: remap article ids to the new node numbers."


def test_lagging_replica_is_caught_by_the_audit():
    log = log_puts(30) + [{"rev": 31, "kind": "delete", "id": "a004"}]
    a, b = new(), new()
    for op in log:
        a.apply(op)
    for op in log[:30]:
        b.apply(op)
    assert not converged([a, b], 31) and converged([a], 31), "HINT: compare every replica with the log."
    live = {f"a{i:03d}" for i in range(30)} - {"a004"}
    served = b.search(X[4], 3, 10)[0]
    assert audit_results(served, live, live)["deleted"] == ["a004"], "HINT: judge by the truth now, not by the replica."


def test_audit_categories():
    got = audit_results(["x", "gone", "secret", "y", "both"], {"x", "y", "secret"}, {"x", "y", "gone"})
    assert got == {"deleted": ["gone", "both"], "unauthorized": ["secret"]}, "HINT: each bad id belongs to one category; a deleted id counts as deleted."
