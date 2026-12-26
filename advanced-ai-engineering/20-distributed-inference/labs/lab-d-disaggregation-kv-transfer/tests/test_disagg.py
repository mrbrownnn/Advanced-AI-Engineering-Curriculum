import pytest

from disagg import DisaggConfig, kv_ready_times, prefill_pool, schedule_link, simulate_disagg
from engine import Times
from transfer_model import layerwise_tail
from workload import Request, make_sessions, make_trace

T = Times(base_s=0.1, per_sequence_s=0.0, prefill_tokens_per_s=1000)
# 1 byte per token and 1000 bytes/s: 1000 tokens need 1 s to prefill and 1 s to send.
CFG = DisaggConfig(1, 1, 1000.0, layerwise=False, bytes_per_token=1.0, layers=4, setup_s=0.5, recompute_chunk=500, times=T)


def req(rid, t, prompt=1000, prefill=None, cached=0, out=3):
    return Request(rid, t, prompt, prompt - cached if prefill is None else prefill, cached, out)


def test_prefill_pool_is_fifo():
    reqs = [req(0, 0.0, 3000), req(1, 0.1, 1000), req(2, 0.2, 1000)]
    assert prefill_pool(reqs, 2, 1000) == [(0.0, 3.0), (0.1, 1.1), (1.1, 2.1)], \
        "HINT: request 2 goes to the replica that is free first, not to the next one in turn."
    reqs = [req(i, 0.0, n) for i, n in enumerate((5000, 3000, 4000, 9000, 1000))]
    assert [start for start, _ in prefill_pool(reqs, 3, 1000)] == [0, 0, 0, 3, 4], \
        "HINT: the earliest free time changes after every assignment."


def test_link_is_one_server():
    assert schedule_link([(2.0, 1000), (0.0, 1000), (0.5, 1000)], 1000) == [3.0, 1.0, 2.0], \
        "HINT: serve by ready time, return in input order."
    assert schedule_link([(0.0, 1000), (5.0, 1000)], 1000) == [1.0, 6.0], "HINT: an idle link cannot send early."


def test_one_request_matches_the_model():
    for layerwise in (False, True):
        cfg = DisaggConfig(1, 1, 400.0, layerwise, 1.0, 4, 0.5)
        got = kv_ready_times([req(0, 0.0)], [(0.0, 1.0)], cfg)[0] - 1.0
        want = layerwise_tail(1000, 400.0, 0.5, 1.0, 4 if layerwise else 1)
        assert got == pytest.approx(want), "HINT: layer k is ready when (k+1)/layers of the prefill is done."


def test_layers_of_different_requests_share_the_link():
    cfg = DisaggConfig(2, 1, 1000.0, True, 1.0, 2, 0.0)
    got = kv_ready_times([req(0, 0.0), req(1, 0.0)], [(0.0, 1.0), (0.0, 1.0)], cfg)
    # Both first layers are ready at 0.5 and both second layers at 1.0. Four sends of 0.5 s from 0.5 on.
    assert got == pytest.approx([2.0, 2.5]), "HINT: two servers send at the same time. The link still sends one chunk at a time."


def test_ttft_parts():
    a, b = simulate_disagg([req(0, 0.0), req(1, 0.0)], CFG)
    assert a.parts == pytest.approx({"prefill_wait": 0, "prefill": 1, "transfer": 1.5, "admit_wait": 0, "first_step": 0.1})
    assert b.parts["prefill_wait"] == pytest.approx(1.0) and b.parts["transfer"] == pytest.approx(1.5)
    assert a.ttft_s == pytest.approx(2.6) and a.tpot_s == pytest.approx(0.1)


def test_cached_tokens_do_not_move():
    a, = simulate_disagg([req(0, 0.0, prompt=4000, prefill=1000, cached=3500)], CFG)
    assert a.parts["prefill"] == pytest.approx(1.0) and a.parts["transfer"] == pytest.approx(1.0), \
        "HINT: compute depends on prefill_tokens, bytes on prompt_tokens - cached_tokens."


def test_failed_transfer_costs_the_link_and_a_recompute():
    ok = simulate_disagg([req(0, 0.0), req(1, 0.0)], CFG)
    bad = simulate_disagg([req(0, 0.0), req(1, 0.0)], CFG, failed={0})
    assert bad[0].parts["transfer"] == ok[0].parts["transfer"], "HINT: the failure is found when the transfer is complete."
    assert bad[0].parts["first_step"] == pytest.approx(2 * 0.1 + 1.0), "HINT: 1000 tokens in chunks of 500, on the decode replica."
    assert bad[1].parts["transfer"] == ok[1].parts["transfer"], "HINT: the bytes were sent, so later requests see the same link."


def test_prefill_on_the_decode_side_skips_pool_and_link():
    out = simulate_disagg([req(0, 0.0, 4000), req(1, 0.0, prompt=4000, prefill=500)], CFG, on_decode={1})
    assert out[1].ttft_s == pytest.approx(0.6), "HINT: prefill_tokens only; the history is already there."
    assert out[1].parts["prefill"] == out[1].parts["transfer"] == 0


def test_parts_add_up_and_nothing_is_lost():
    trace = make_trace(4, 20, 4000, seed=1)
    cfg = DisaggConfig(2, 2, 40e9)
    out = simulate_disagg(trace, cfg, failed={3, 5}, on_decode={4, 9})
    assert [o.rid for o in out] == [r.rid for r in trace], "HINT: one outcome per request, in request order."
    for o in out:
        assert sum(o.parts.values()) == pytest.approx(o.ttft_s) and min(o.parts.values()) >= -1e-9, \
            "HINT: the parts must cover the time from arrival to first token without overlap."


def test_sessions_are_consistent():
    for keep in (False, True):
        for r in make_sessions(1.0, 60, 1, decode_side_keeps_history=keep):
            assert r.prompt_tokens >= r.prefill_tokens and (r.cached_tokens > 0) <= keep
