"""Red until starter/bugged_checkpoint.py is fixed. Independent of your other code."""
from bugged_checkpoint import CheckpointStore, Tailer, checkpoint, recover
from sim import Crash, History, Injector


def seen(state, event):
    return {"ids": state.get("ids", []) + [event["n"]]}


def scenario(crash_at=None, burst=5, page=3):
    history, store = History(), CheckpointStore()
    history.inj = Injector() if crash_at is None else Injector(crash_at)
    n = 0
    try:
        for _ in range(4):
            tailer = Tailer(store, seen, page)
            for _ in range(burst):
                history.append("SignalReceived", n=n)
                n += 1
            checkpoint(history, store, tailer)
    except Crash:
        pass
    return history, store


def test_recovery_equals_full_replay_at_every_crash_point():
    for burst, page in ((1, 3), (3, 3), (5, 3), (2, 1)):
        points = len(scenario(burst=burst, page=page)[0].inj.trace)
        for at in [None, *range(points)]:
            history, store = scenario(at, burst, page)
            full = {}
            for event in history.events:
                full = seen(full, event)
            got = recover(history, store, seen)
            assert got == full, (f"HINT: checkpoint+suffix != full fold (burst={burst}, page={page}, "
                                 f"crash={at}). Log what each checkpoint claims to cover.")
