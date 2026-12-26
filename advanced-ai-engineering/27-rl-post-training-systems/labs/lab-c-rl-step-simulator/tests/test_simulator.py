"""Hand-made schedules and invariants. No constant here comes from a simulation run."""
from collections import Counter

import pytest

from simulator import run_async, run_sync, staleness
from world import Config, draw_lengths

# One token takes one second. Two rollout slots, one training GPU, updates take 10 s, pushes 2 s.
TINY = Config(batch=2, gpus=2, rollout_gpus=1, slots_per_gpu=2, rate=1.0, train_gpu_seconds=10,
              model_bytes=2, local_bandwidth=4, link_bandwidth=1)
BIG = Config(batch=32, slots_per_gpu=2)


def times(run):
    return [(u.version, u.start, u.end, u.pushed) for u in run.updates]


def test_sync_disaggregated_by_hand():
    run = run_sync(TINY, [5, 9, 4, 3], 2, "disaggregated")
    assert times(run) == [(0, 9, 19, 21), (1, 25, 35, 37)], "HINT: wait for the longest, train, push, repeat."


def test_sync_colocated_by_hand():
    run = run_sync(TINY, [5, 9, 4, 3], 2, "colocated")
    assert times(run) == [(0, 9, 14, 14.5), (1, 18.5, 23.5, 24)], \
        "HINT: both GPUs train, and the push stays on the local interconnect."


def test_sync_with_fewer_slots_than_responses():
    cfg = Config(batch=4, gpus=2, rollout_gpus=1, slots_per_gpu=2, rate=1.0, train_gpu_seconds=1, model_bytes=0)
    run = run_sync(cfg, [6, 2, 3, 4], 1, "disaggregated")
    assert run.updates[0].start == 9, "HINT: the third starts at 2, the fourth at 5. The slowest response alone is not the answer."


def test_async_by_hand():
    run = run_async(TINY, [5, 9, 4, 3, 20, 1, 1, 1], 3, eta=1)
    assert times(run)[:2] == [(0, 9, 19, 21), (1, 21, 31, 33)], \
        "HINT: at time 9 two are done, so training starts. Four are done long before 21."
    first = {t.index: t for t in run.trajectories}
    assert (first[2].start, first[3].start) == (5, 9), "HINT: a free slot starts at once if the rule allows it."
    assert first[5].start == 21 and first[4].start == 21, "HINT: trajectory 5 (1-indexed) needs version 1 when eta = 1."


def test_consumption_follows_finishing_order():
    run = run_async(TINY, [30, 5, 6, 1, 1, 1], 1, eta=1)
    assert sorted(t.index for t in run.trajectories if t.consumed_by == 0) == [1, 2], \
        "HINT: the trainer takes what finished first, not what started first."


def test_staleness_split_by_hand():
    run = run_async(TINY, [5, 9, 25, 3, 1, 1, 1, 1, 1, 1], 4, eta=1)
    slow = next(t for t in run.trajectories if t.index == 2)
    assert slow.end == 30 and staleness(slow) == (1, slow.consumed_by - 1), \
        "HINT: the push at 21 happened while this one was decoding. The rest of its lag is waiting."


@pytest.mark.parametrize("sync_every", [1, 3])
def test_eta_zero_is_the_synchronous_schedule(sync_every):
    cfg = Config(batch=32, slots_per_gpu=2, sync_every=sync_every)
    lengths = draw_lengths(32 * 12, 1.0, 0)
    a, b = run_async(cfg, lengths, 8, 0), run_sync(cfg, lengths, 8, "disaggregated")
    for x, y in zip(times(a), times(b)):
        assert x == pytest.approx(y), "HINT: with eta = 0 nothing of the next batch may start before the push ends."


@pytest.mark.parametrize("eta", [0, 1, 4])
def test_async_invariants(eta):
    run = run_async(BIG, draw_lengths(32 * 40, 1.2, 1), 25, eta)
    assert [u.version for u in run.updates] == list(range(25)), "HINT: one version per update."
    counts = Counter(t.consumed_by for t in run.trajectories if t.consumed_by is not None)
    assert all(counts[v] == 32 for v in range(25)), "HINT: every update takes exactly B, each trajectory once."
    for t in run.trajectories:
        assert t.index // 32 <= t.version_start + eta, "HINT: admission is checked with the version at the start."
        if t.consumed_by is not None:
            assert t.end <= run.updates[t.consumed_by].start, "HINT: a batch holds finished trajectories only."
            assert min(staleness(t)) >= 0, "HINT: versions do not go backwards."
    marks = sorted([(t.start, 1) for t in run.trajectories] + [(t.end, -1) for t in run.trajectories])
    level = peak = 0
    for _, d in marks:
        level += d
        peak = max(peak, level)
    assert peak <= run.slots, "HINT: a slot decodes one trajectory at a time."


def test_async_does_not_leave_allowed_slots_idle():
    run = run_async(BIG, draw_lengths(32 * 40, 1.2, 1), 25, 2)
    ends = {0.0} | {t.end for t in run.trajectories} | {u.pushed for u in run.updates}
    assert all(any(abs(t.start - e) < 1e-9 for e in ends) for t in run.trajectories), \
        "HINT: a start happens when a slot frees or when a new version opens admission, never in between."


def test_equal_lengths_keep_the_lag_within_eta():
    run = run_async(BIG, draw_lengths(32 * 40, 0.0, 0), 20, 2)
    assert max(sum(staleness(t)) for t in run.trajectories if t.consumed_by is not None) <= 2, \
        "HINT: without overtaking, the rule bounds the lag by eta."


def test_rare_pushes_make_rollout_weights_old():
    cfg = Config(batch=32, slots_per_gpu=2, sync_every=4)
    run = run_sync(cfg, draw_lengths(32 * 8, 0.5, 0), 8, "disaggregated")
    assert [sum(staleness(next(t for t in run.trajectories if t.consumed_by == v))) for v in range(8)] == [0, 1, 2, 3] * 2, \
        "HINT: between pushes the trainer moves on and the sampler does not."
    assert [u.pushed > u.end for u in run.updates] == [False, False, False, True] * 2, "HINT: push after every 4th update."


def test_async_rollout_weights_change_only_at_a_push():
    cfg = Config(batch=32, slots_per_gpu=2, sync_every=4)
    run = run_async(cfg, draw_lengths(32 * 40, 0.5, 0), 16, 1)
    seen = {t.version_start for t in run.trajectories} | {t.version_end for t in run.trajectories}
    assert seen >= {0, 4, 8} and all(v % 4 == 0 for v in seen), \
        "HINT: the trainer's version and the rollout weights are two different numbers."
