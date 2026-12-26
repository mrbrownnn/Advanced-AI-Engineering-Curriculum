import pytest
from prefix_cache import (CacheUsage, PrefixCache, breakeven_hit_share, breakeven_reads,
                          cost_factor, poisson_hit_share)
from traffic import READ_MULT, WRITE_MULT, prefix_requests


def small():
    return PrefixCache(ttl_s=10, min_tokens=4, block=2)


def test_write_then_read():
    c = small()
    p = list(range(10))
    assert c.access(p, 8, 0) == CacheUsage(0, 8, 2), "HINT: first sight is a write"
    assert c.access(p, 8, 1) == CacheUsage(8, 0, 2)


def test_longest_exact_prefix():
    c = small()
    c.access([1, 2, 3, 4, 5, 6, 7, 8], 8, 0)
    assert c.access([1, 2, 3, 4, 5, 6, 9, 9], 8, 1) == CacheUsage(6, 2, 0), "HINT: partial prefix reuse"
    assert c.access([9, 2, 3, 4, 5, 6, 7, 8], 8, 2).read == 0, "HINT: identity starts at token 0"
    assert c.access([1, 2, 3, 4, 5, 6, 7, 8], 6, 3) == CacheUsage(6, 0, 2), "HINT: not past the breakpoint"


def test_minimum_length_and_bounds():
    c = small()
    c.access([7, 7, 1, 1, 1, 1], 6, 0)
    assert c.access([7, 7, 2, 2, 2, 2], 6, 1).read == 0, "HINT: a match shorter than the minimum is no match"
    assert c.access([1, 2, 3], 3, 0) == CacheUsage(0, 0, 3)
    assert c.access([1, 2, 3], 3, 1) == CacheUsage(0, 0, 3), "HINT: short prefixes are never cached"
    assert PrefixCache(10, 3, 2).access([1, 2, 3, 4], 3, 0) == CacheUsage(0, 3, 1)
    with pytest.raises(ValueError):
        c.access([1], 2, 0)


def test_ttl_is_refreshed_by_use():
    c = small()
    p = list(range(8))
    for t in (0, 10, 20, 30):
        usage = c.access(p, 8, t)
    assert usage.read == 8, "HINT: a read restarts the clock"
    assert c.access(p, 8, 40.001).read == 0, "HINT: expired means expired"


def test_lesson_22_4_arithmetic():
    h = poisson_hit_share(600, 300)
    assert h == pytest.approx(0.3935, abs=1e-4)
    assert cost_factor(h, 1.25, 0.1) == pytest.approx(0.7975, abs=1e-4)
    assert breakeven_hit_share(1.25, 0.1) == pytest.approx(0.2174, abs=1e-4)
    assert (breakeven_reads(1.25, 0.1), breakeven_reads(2.0, 0.1)) == (1, 2), "HINT: whole reads"
    assert breakeven_reads(1.5, 0.5) == 2, "HINT: a tie is not a saving"


def share(requests, **kw):
    cache = PrefixCache(**kw)
    used = [cache.access(r.prompt, r.breakpoint, r.at_s) for r in requests]
    return sum(u.read for u in used) / sum(r.breakpoint for r in requests)


def test_layout_and_gap_behaviour():
    assert share(prefix_requests("dynamic_first", 500)) < 0.05, "HINT: a new first token each time"
    assert share(prefix_requests("stable_first", 500)) > 0.8
    measured = share(prefix_requests("stable_first", 4000, mean_gap_s=600))
    assert measured == pytest.approx(poisson_hit_share(600, 300), abs=0.03), "HINT: compare with 1-exp(-tau/g)"
    assert share(prefix_requests("stable_first", 500, stable_len=512)) == 0, "HINT: below the minimum"
    assert cost_factor(0, WRITE_MULT, READ_MULT) > 1
