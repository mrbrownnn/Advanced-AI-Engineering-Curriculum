import random

import pytest

import stream
import wire

EVENTS = wire.two_calls()
DATA = wire.encode(EVENTS)
ARGS = {0: {"city": "Đà Nẵng"}, 1: {"unit": "C"}}


def apply(events, cancel=False):
    a = stream.Assembler()
    for e in events:
        a.apply(e)
    if cancel:
        a.cancel()
    return a.result()


def done(r):
    return r.terminal, {i: c.arguments for i, c in r.calls.items()}


def test_fixture_sizes_match_the_lesson():
    assert (len(wire.encode_event(EVENTS[2])), len(DATA)) == (75, 580)


def test_three_reads_one_event():
    raw = wire.encode_event(EVENTS[2])
    f = stream.Framer()
    got = [f.feed(chunk) for chunk in (raw[:68], raw[68:74], raw[74:])]
    assert got == [[], [], [EVENTS[2]]], "HINT: a transport read is not a unit of meaning"


def test_every_partition_of_the_smallest_stream():
    raw = 'id: 1\nevent: x\ndata: "Đ"\n\n'.encode()[-12:]
    assert len(raw) == 12 and raw.startswith(b"data: ")
    head = b"id: 1\nevent: x\n"
    for mask in range(2 ** 11):
        f = stream.Framer()
        chunks = [head] + wire.split(raw, [i + 1 for i in range(11) if mask >> i & 1])
        got = [e for c in chunks for e in f.feed(c)]
        assert got == [wire.Event(1, "x", "Đ")], f"HINT: partition {mask:011b} of the last 12 bytes"


def test_single_cuts_and_random_partitions():
    rng = random.Random(0)
    cuts = [[i] for i in range(1, len(DATA))] + [list(range(1, len(DATA)))]
    cuts += [sorted(rng.sample(range(1, len(DATA)), rng.randint(2, 40))) for _ in range(300)]
    for c in cuts:
        assert done(stream.assemble(wire.split(DATA, c))) == ("complete", ARGS), f"HINT: fails at cuts {c[:3]}"


def test_delta_boundaries_do_not_matter():
    for size in (1, 2, 5, 100):
        pairs = [("tool_call.start", EVENTS[0].data)]
        text = '{"city":"Đà Nẵng"}'
        pairs += [("tool_call.delta", {"index": 0, "delta": text[i:i + size]}) for i in range(0, len(text), size)]
        pairs += [("tool_call.done", {"index": 0}), ("response.completed", {})]
        assert done(apply(wire.numbered(pairs))) == ("complete", {0: ARGS[0]})


@pytest.mark.parametrize("n", [4, 6, 8])
def test_end_of_stream_is_not_completion(n):
    r = apply(EVENTS[:n])
    assert r.terminal == "truncated", "HINT: parseable is not complete"
    if n <= 6:
        assert all(c.arguments is None for c in r.calls.values()), "HINT: which event authorizes parsing?"


def test_partial_event_is_never_dispatched():
    r = stream.assemble([DATA[:-1]])
    assert r.terminal == "truncated"


def _ev(i, t, **d):
    return wire.Event(i, t, d)


def test_exact_redelivery_is_dropped():
    events = EVENTS[:5] + [EVENTS[4], EVENTS[0]] + EVENTS[5:]
    assert done(apply(events)) == ("complete", ARGS), "HINT: a redelivered event must not be appended again"


@pytest.mark.parametrize("events", [
    EVENTS[:4] + [EVENTS[5]] + EVENTS[6:],                        # a delta lost
    EVENTS[:2] + [EVENTS[3], EVENTS[2]] + EVENTS[4:],             # reordered
    EVENTS[:5] + [_ev(5, "tool_call.delta", index=0, delta="x")],  # same id, other content
    EVENTS[:7] + [_ev(8, "tool_call.delta", index=0, delta="x")],  # delta after done
    EVENTS + [_ev(10, "text.delta", delta="x")],                  # after terminal
    EVENTS[:6] + [_ev(7, "response.completed")],                  # completed, calls open
    [_ev(1, "tool_call.delta", index=0, delta="{}")],
    [EVENTS[0], _ev(2, "tool_call.start", index=0, id="z", name="n")],
    [EVENTS[0], _ev(2, "tool_call.delta", index=0, delta="12"), _ev(3, "tool_call.done", index=0)],
    [_ev(1, "mystery")]])
def test_protocol_faults_fail_closed(events):
    assert apply(events).terminal == "failed", "HINT: which legal order does this break?"


def test_other_terminals():
    assert apply(EVENTS[:4], cancel=True).terminal == "cancelled"
    assert apply(EVENTS, cancel=True).terminal == "complete", "HINT: cancel can lose the race"
    assert apply([_ev(1, "refusal", reason="r")]).terminal == "refused"
    assert apply([_ev(1, "response.incomplete", reason="length")]).terminal == "truncated"
    assert apply([_ev(1, "error", **{"class": "x"})]).terminal == "failed"
