"""Lab C: clusters and split boundaries (Lesson 8.4)."""
import random

import pytest

import splits as Sp
from world import make_events


def test_clusters_are_transitive():
    ids = [f"d{i}" for i in range(8)]
    c = Sp.cluster(ids, [("d5", "d6"), ("d3", "d4"), ("d4", "d5"), ("d1", "d0")])
    assert {i for i in ids if c[i] == "d3"} == {"d3", "d4", "d5", "d6"}, "HINT: matches chain; follow them to the end."
    assert c["d1"] == c["d0"] == "d0" and c["d7"] == "d7", "HINT: canonical = smallest id; singletons keep their own."


@pytest.mark.parametrize("seed", range(5))
def test_clusters_do_not_depend_on_pair_order(seed):
    rng = random.Random(seed)
    ids = [f"d{i:02d}" for i in range(50)]
    pairs = [tuple(rng.sample(ids, 2)) for _ in range(35)]
    base = Sp.cluster(ids, pairs)
    assert all(base[a] == base[b] for a, b in pairs), "HINT: matched ids must share a cluster."
    assert all(base[i] == min(j for j in ids if base[j] == base[i]) for i in ids), "HINT: canonical is the smallest id."
    rng.shuffle(pairs)
    assert Sp.cluster(ids, [(b, a) for a, b in pairs]) == base, "HINT: a match has no direction and no order."


ROWS = [{"entity": e, "t": t} for e, t in [("a", 0.1), ("a", 0.9), ("b", 0.2), ("b", 0.8), ("c", 0.5)]]


def test_split_rules():
    assert Sp.split_rows(ROWS, cutoff=0.5) == ([0, 2], [1, 3, 4], []), "HINT: t >= cutoff is test."
    assert Sp.split_rows(ROWS, held_out={"b"}) == ([0, 1, 4], [2, 3], []), "HINT: an entity is on one side only."
    assert Sp.split_rows(ROWS, cutoff=0.5, held_out={"b"}) == ([0], [3], [1, 2, 4]), \
        "HINT: a late row of a training entity, or an early row of a held-out one, fits neither side."
    with pytest.raises(ValueError):
        Sp.split_rows(ROWS)


def test_audit_counts_each_leak():
    rows = make_events(0, entities=40)
    idx = list(range(len(rows)))
    rand = Sp.audit_split(rows, idx[::2], idx[1::2])
    assert rand["shared_entities"] > 30 and rand["test_rows_before_train_end"] > 200, "HINT: a row split leaks both."
    held = {f"e{i}" for i in range(10)}
    clean = Sp.audit_split(rows, *Sp.split_rows(rows, 0.6, held)[:2])
    assert clean == {"shared_rows": 0, "shared_entities": 0, "test_rows_before_train_end": 0}, "HINT: both rules together."
    assert Sp.audit_split(rows, *Sp.split_rows(rows, 0.6)[:2])["shared_entities"] > 0, "HINT: time alone keeps entities on both sides."
    assert Sp.audit_split(ROWS, [0, 2], [2, 3])["shared_rows"] == 1, "HINT: do not trust the split to be disjoint."


def test_audit_sees_related_items():
    got = Sp.audit_split(ROWS, [0, 2], [3, 4], cluster_of=["k1", "k2", "k3", "k4", "k1"])
    assert got["shared_clusters"] == 1 and got["shared_entities"] == 1, \
        "HINT: rows 0 and 4 are near-duplicates although their entities differ."
