"""Copies are conserved, the slowest device sets the time, and README numbers hold."""
import numpy as np
import pytest

import cluster as C
from step import binding_term, expert_seconds, network_bound, step_seconds
from traffic import Traffic, count_copies, imbalance, layer_seconds, screen_seconds, threshold_bandwidth

SMALL = C.Cluster(nodes=2, gpus_per_node=2)     # devices 0, 1 on node 0 and 2, 3 on node 1


def lists(t):
    return [np.asarray(x).tolist() for x in (t.inter_send, t.inter_recv, t.intra_send, t.intra_recv)]


def test_readme_screens():
    assert screen_seconds(32, 9, 7000, 3, 50e9) == pytest.approx(120.96e-6), "HINT: both directions, every selected expert."
    assert screen_seconds(32, 9, 7168, 3, 40e9) == pytest.approx(154.83e-6, rel=1e-4)
    assert screen_seconds(32, 9, 7168, 3, 40e9, 1.5) == pytest.approx(232.24e-6, rel=1e-4), "HINT: Gamma stretches time."
    assert screen_seconds(32, 9, 7168, 3, 160e9) == pytest.approx(38.71e-6, rel=1e-3)
    bw = threshold_bandwidth(32, 9, 7168, 3, 58, 8.98e-3)
    assert bw == pytest.approx(40e9, rel=1e-3), "HINT: 58 layers at 40 GB/s take 8.98 ms."
    assert threshold_bandwidth(32, 9, 7168, 3, 58, 8.98e-3, 1.5) == pytest.approx(1.5 * bw), "HINT: a hot receiver needs more."


def test_direct_copies():
    # Token on device 0; experts on 0 (itself), 1 (same node), 3 and 3 (other node).
    t = count_copies(SMALL, np.array([0]), np.array([[0, 1, 3, 3]]), dedup=False)
    assert lists(t) == [[2, 0, 0, 0], [0, 0, 0, 2], [1, 0, 0, 0], [0, 1, 0, 0]], \
        "HINT: self copies are free, and each remote expert gets its own copy."


def test_deduplicated_copies():
    t = count_copies(SMALL, np.array([0]), np.array([[0, 1, 3, 3]]), dedup=True)
    # One slow copy to relay 2, then two fast copies 2 -> 3, plus the local copy 0 -> 1.
    assert lists(t) == [[1, 0, 0, 0], [0, 0, 1, 0], [1, 0, 2, 0], [0, 1, 0, 2]], \
        "HINT: the relay has the source's local rank; it forwards once per selected expert."
    t = count_copies(SMALL, np.array([1, 1]), np.array([[3, 2], [3, 3]]), dedup=True)
    assert lists(t) == [[0, 2, 0, 0], [0, 0, 0, 2], [0, 0, 0, 1], [0, 0, 1, 0]], \
        "HINT: deduplicate per token, not across tokens. A relay that owns the expert sends nothing."


def test_copies_are_conserved():
    rng = np.random.default_rng(4)
    cl, source, serving = C.Cluster(), np.arange(640) % 64, rng.integers(0, 64, (640, 8))
    for dedup in (False, True):
        t = count_copies(cl, source, serving, dedup)
        assert t.inter_send.sum() == t.inter_recv.sum() and t.intra_send.sum() == t.intra_recv.sum(), \
            "HINT: every copy that leaves arrives."
        assert all(len(x) == 64 for x in (t.inter_send, t.inter_recv, t.intra_send, t.intra_recv)), "HINT: idle devices too."
    nodes = [len({d // 8 for d in row} - {s // 8}) for s, row in zip(source.tolist(), serving.tolist())]
    assert count_copies(cl, source, serving, True).inter_send.sum() == sum(nodes), "HINT: one slow copy per remote node."


def test_imbalance_counts_idle_devices():
    assert imbalance(np.array([4, 0, 0, 0])) == 4 and imbalance(np.array([2, 2])) == 1, "HINT: mean over all devices."
    assert imbalance(np.zeros(3)) == 1


def test_layer_time_follows_the_slowest_device():
    cl = C.Cluster(nodes=2, gpus_per_node=2, inter_bytes_per_s=10.0, intra_bytes_per_s=100.0)
    t = Traffic(np.array([1, 1, 1, 1]), np.array([0, 0, 0, 4]), np.array([5, 0, 0, 0]), np.array([1, 2, 1, 1]))
    s = layer_seconds(cl, t, width=10, dispatch_bytes=1, combine_bytes=2)
    assert s["inter"] == pytest.approx(4 * 30 / 10), "HINT: the busiest receiver finishes last, in both phases."
    assert s["intra"] == pytest.approx(5 * 30 / 100), "HINT: a busy sender is a bottleneck too."


def test_expert_time():
    cl = C.Cluster(flops_per_s=1000.0, hbm_bytes_per_s=100.0)
    calls = np.array([[1, 1, 1, 0], [0, 0, 0, 40]])
    # Device 0: 3 reads of 10 parameters = 0.3 s against 0.06 s. Device 1: 800 FLOPs = 0.8 s against 0.1 s.
    assert expert_seconds(cl, calls, 10, 1) == pytest.approx(0.8), "HINT: a hot expert is read once and computed often."
    assert expert_seconds(cl, calls[:1], 10, 1) == pytest.approx(0.3), "HINT: an expert that nobody called is not read."
    split = np.array([[40, 0], [0, 40]])
    assert expert_seconds(cl, split, 10, 1) == pytest.approx(0.8), "HINT: devices work in parallel."


def test_step_and_binding():
    p = {"base": 3.0, "expert": 1.0, "inter": 2.0, "intra": 1.5}
    assert step_seconds(p, 5.0, 10, overlap=False) == pytest.approx(80), "HINT: outside_s counts once."
    assert step_seconds(p, 5.0, 10, overlap=True) == pytest.approx(45), "HINT: per layer, the larger side remains."
    assert binding_term(p) == "base" and not network_bound(p), "HINT: 3.5 s of network against 4 s of compute."
    p["intra"] = 2.5
    assert binding_term(p) == "base" and network_bound(p), "HINT: the two tiers add up even if neither is the largest term."
    assert binding_term({"base": 1, "expert": 2, "inter": 2, "intra": 2}) == "expert"
