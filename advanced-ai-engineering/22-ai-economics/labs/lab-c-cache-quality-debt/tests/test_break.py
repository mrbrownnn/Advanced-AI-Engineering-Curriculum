"""Stays red until the planted defect in bugged_semantic_cache.py is fixed."""
import numpy as np
from bugged_semantic_cache import SemanticCache
from traffic import queries


def unit(*v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


def test_tenant_and_threshold():
    c = SemanticCache(0.9, 100)
    c.insert("a", unit(1, 0), 1, 0)
    assert c.lookup("b", unit(1, 0), 1) is None, "HINT: never across tenants"
    assert c.lookup("a", unit(0, 1), 1) is None
    assert c.lookup("a", unit(1, 0.1), 1).answer == 1


def test_no_answer_older_than_the_ttl_is_served():
    ttl, born, oldest = 600.0, {}, 0.0
    cache = SemanticCache(0.85, ttl)
    for i, q in enumerate(queries(2000)):
        entry = cache.lookup(q.tenant, q.vector, q.at_s)
        if entry is None:
            born[i] = q.at_s
            cache.insert(q.tenant, q.vector, i, q.at_s)
        else:
            oldest = max(oldest, q.at_s - born[entry.answer])
    assert 0 < oldest <= ttl, f"HINT: oldest served answer was {oldest:.0f}s old; measure age by answer"
