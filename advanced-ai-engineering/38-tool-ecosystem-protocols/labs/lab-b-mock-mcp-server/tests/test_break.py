"""Stays red until starter/bugged_cache.py is fixed."""
from bugged_cache import ToolListCache
from wire import SimClock


def run(read_every, ttl_s=60, horizon=600):
    clock = SimClock()
    cache = ToolListCache(clock)
    fetches = 0
    for t in range(0, horizon, read_every):
        clock.advance_to(t)
        if cache.get("https://tools.example", "alice") is None:
            cache.put("https://tools.example", "alice", [{"name": "a"}], ttl_s * 1000, "private")
            fetches += 1
    return fetches


def test_refetch_rate_follows_ttl():
    assert run(read_every=100) == 6, "HINT: with rare reads every read should miss."
    assert run(read_every=10) == 10, "HINT: count fetches per TTL interval as reads get more frequent."
    assert run(read_every=1) == 10, "HINT: the server promised freshness for ttlMs from WHEN?"
