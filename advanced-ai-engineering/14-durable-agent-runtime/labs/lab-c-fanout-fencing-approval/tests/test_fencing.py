import pytest
from fencing import FencedResource, take_over
from parties import LeaseService
from sim import Crash, Injector, SimClock, TxStore


def trace(stale_position, barrier, enforce=True):
    """W1 holds epoch 7, pauses, W2 takes over. W1's write `c` lands at the position:
    "before_takeover", "before_first_write" (after takeover) or "after_first_write"."""
    clock, store = SimClock(), TxStore()
    lease, resource = LeaseService(clock), FencedResource(store, enforce=enforce)
    old = lease.grant("W1")
    assert resource.write(old, "a") == "accepted"
    clock.advance(11)
    stale = lambda: resource.write(old, "c")
    answer = stale() if stale_position == "before_takeover" else None
    new = take_over(lease, "W2", [resource], barrier=barrier)
    if stale_position == "before_first_write":
        answer = stale()
    resource.write(new, "b")
    if stale_position == "after_first_write":
        answer = stale()
    return answer, FencedResource(store), new  # a restarted resource process


def test_lesson_trace():
    answer, resource, new = trace("after_first_write", barrier=False)
    assert (answer, resource.values, resource.last_epoch, new) == ("STALE_EPOCH", ["a", "b"], 8, 8)


def test_epoch_sequence_from_guided_practice():
    resource = FencedResource(TxStore(), last_epoch=11)
    got = [resource.write(e, i) for i, e in enumerate([12, 11, 12, 13, 12])]
    assert got == ["accepted", "STALE_EPOCH", "accepted", "accepted", "STALE_EPOCH"]
    assert resource.last_epoch == 13


@pytest.mark.parametrize("barrier,position,expected", [
    (False, "before_first_write", "accepted"),
    (True, "before_first_write", "STALE_EPOCH"),
    (True, "after_first_write", "STALE_EPOCH"),
    (True, "before_takeover", "accepted"),
])
def test_takeover_window(barrier, position, expected):
    assert trace(position, barrier)[0] == expected, "HINT: what has the resource seen at that moment?"


def test_unfenced_accepts_stale_write_after_new_owner():
    answer, resource, _ = trace("after_first_write", barrier=True, enforce=False)
    assert answer == "accepted" and resource.values == ["a", "b", "c"]


def test_crash_at_every_boundary_of_takeover():
    def build(*crash):
        clock, store = SimClock(), TxStore()
        lease = LeaseService(clock)
        resources = [FencedResource(store, "x"), FencedResource(store, "y")]
        lease.grant("W1")
        clock.advance(11)
        store.inj = Injector(*crash)
        return lease, resources, store

    lease, resources, store = build()
    take_over(lease, "W2", resources)
    for i, label in enumerate(store.inj.trace):
        lease, resources, store = build(i)
        with pytest.raises(Crash):
            take_over(lease, "W2", resources)
        epoch = take_over(lease, "W2", resources)
        assert all(r.last_epoch == epoch for r in resources), f"HINT: crash at {label}: every resource"
        assert all(r.values == [] for r in resources)
