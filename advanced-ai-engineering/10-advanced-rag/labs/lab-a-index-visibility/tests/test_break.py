"""BREAK: one real defect in starter/bugged_cache.py. Passes once the defect is gone."""
import bugged_cache
from substrate import Replica

HINT = ("HINT: at the same instant, probe the replica directly and through the cache. "
        "Split answers by source and by the `complete` flag, then compare versions.")


def run(replica, times, need, ttl=60.0):
    cache = bugged_cache.SnapshotCache(ttl)
    return cache, [(t, cache.get("t1", "q", need(t), replica, t)) for t in times]


def test_answers_labelled_complete_satisfy_the_request():
    r2 = Replica("R2", [(0.0, 7), (19.0, 8)])
    _, out = run(r2, [12.2 + i for i in range(60)], lambda t: 8)
    wrong = [round(t, 1) for t, s in out if s.complete and s.version < 8]
    assert not wrong, f"{len(wrong)} of 60 answers claim v8 but carry v7 (first at t={wrong[0]}). {HINT}"
    assert out[-1][1].version == 8, HINT


def test_cache_still_caches():
    fresh = Replica("R1", [(0.0, 8)])
    cache, out = run(fresh, [float(t) for t in range(120)], lambda t: 8)
    assert (cache.hits, cache.misses) == (118, 2), "HINT: keep the TTL and the hits; do not disable the cache."


def test_tenants_do_not_share_entries():
    cache = bugged_cache.SnapshotCache(60.0)
    cache.get("t1", "q", 1, Replica("R", [(0.0, 1)]), 0.0)
    assert cache.get("t2", "q", 1, Replica("R", [(0.0, 2)]), 1.0).version == 2, \
        "HINT: access scope is part of the cache key."
