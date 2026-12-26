"""Small timelines you can check on paper. 1000 tokens/s, 0.1 s per output token."""
import pytest

from fleet import Config, Fleet
from router import affinity, least_loaded
from trace import Request, make_trace, zipf_shares

CFG = dict(prefill_tokens_per_s=1000, tpot_s=0.1, cache_prefixes=2, detect_s=1.0, reload_s=10.0)


def fleet(replicas=1, policy=least_loaded, **kw):
    return Fleet(Config(replicas, **{**CFG, **kw}), policy)


def req(rid, t, prefix=0, prefix_tokens=800, suffix=200, out=11):
    return Request(rid, t, prefix, prefix_tokens, suffix, out)


def test_fifo_prefill_and_cache_hit():
    a, b = fleet().run([req(0, 0.0), req(1, 0.5)])
    assert (a.first_s, a.finish_s) == pytest.approx((1.0, 2.0)), "HINT: 11 output tokens have 10 gaps."
    assert b.first_s == pytest.approx(1.2), \
        "HINT: the second request waits for the first, then finds the prefix in the cache."
    assert (a.cached, b.cached) == (False, True)
    assert a.tpot_s == pytest.approx(0.1)


def test_cache_is_lru_and_bounded():
    order = [0, 1, 0, 2, 0, 1]     # capacity 2: 1 is evicted by 2, because 0 was used more recently
    jobs = fleet().run([req(i, 10.0 * i, prefix=p) for i, p in enumerate(order)])
    assert [j.cached for j in jobs] == [False, False, True, False, True, False], \
        "HINT: a hit makes the prefix recent again, and the least recent one leaves."


def test_straggler_slows_prefill_and_decode():
    j, = fleet().run([req(0, 1.0)], slowdowns=[(0.0, 0, 1.5)])
    assert (j.ttft_s, j.tpot_s) == pytest.approx((1.5, 0.15)), "HINT: the whole group waits for the slow rank."


def test_fault_during_decode():
    f = fleet(2)
    j, = f.run([req(0, 0.0)], faults=[(1.55, 0)])
    # 6 tokens at 1.0 .. 1.5. Detected at 2.55. The other replica prefills 800 + 200 + 6 tokens.
    assert j.replicas == [0, 1], "HINT: the lost job must be routed again after detection."
    assert j.first_s == pytest.approx(1.0), "HINT: the client already has the first token. TTFT cannot change."
    assert j.finish_s == pytest.approx(2.55 + 1.006 + 0.4), \
        "HINT: tokens the client already has are now part of the prompt, and they are not produced twice."
    assert j.tpot_s > 0.2, "HINT: the stall belongs to the gaps after the first token."
    assert f.back_s == [(0, pytest.approx(12.55))], "HINT: recovery is detection plus reload."


def test_fault_during_prefill_ignores_the_old_completion():
    f = fleet(2)
    a, b = f.run([req(0, 0.0), req(1, 5.0, prefix=1)], faults=[(0.5, 0)])
    assert a.first_s == pytest.approx(2.5), "HINT: a completion event from before the fault is still in the queue."
    assert all(end <= 0.5 or start >= 1.5 for _, start, end, _ in f.prefill_log)


def test_old_events_are_ignored_even_after_a_fast_return():
    f = fleet(1, detect_s=0.1, reload_s=0.1)
    a, = f.run([req(0, 0.0)], faults=[(0.5, 0)])
    assert a.first_s == pytest.approx(1.7) and len(f.prefill_log) == 1, \
        "HINT: the replica is alive again when the old completion event arrives. What else changed at the fault?"
    b, = fleet(1, detect_s=0.1, reload_s=0.1).run([req(0, 0.0)], faults=[(1.25, 0)])
    assert b.finish_s == pytest.approx(1.45 + 1.003 + 0.7), \
        "HINT: 3 tokens were delivered, so 8 remain. The old decode event at 2.0 is stale."


def test_requests_sent_to_a_dead_replica_wait_for_detection():
    f = fleet(1)
    a, b = f.run([req(0, 0.0), req(1, 3.2)], faults=[(3.0, 0)])
    assert a.finish_s == pytest.approx(2.0)
    assert b.first_s == pytest.approx(14.0 + 1.0), \
        "HINT: the only replica returns at 14.0 with an EMPTY cache, so the prefix is prefilled again."


def test_second_fault_while_down_changes_nothing():
    f = fleet(1)
    j, = f.run([req(0, 0.0)], faults=[(0.5, 0), (4.0, 0)])
    assert f.back_s == [(0, pytest.approx(11.5))] and j.finish_s == pytest.approx(13.5)


def test_conservation_under_faults():
    trace = make_trace(8.0, 60.0, zipf_shares(6, 1.0), seed=3, prefix_tokens=100, suffix_tokens=30, output_tokens=20)
    f = fleet(3, policy=affinity)
    jobs = f.run(trace, faults=[(10.0, 0), (12.0, 1), (12.5, 2), (40.0, 1)], slowdowns=[(20.0, 2, 2.0)])
    assert all(j.finish_s is not None for j in jobs), "HINT: some job was lost. Follow one rid through on_fault."
    assert all(j.arrival_s < j.first_s <= j.finish_s for j in jobs)
    assert not any(r.queue or r.running or r.decoding for r in f.replicas)
    for i in range(3):
        spans = sorted((a, b) for rep, a, b, _ in f.prefill_log if rep == i)
        assert all(b <= a2 + 1e-9 for (_, b), (a2, _) in zip(spans, spans[1:])), \
            "HINT: one replica ran two prefills at the same time."
