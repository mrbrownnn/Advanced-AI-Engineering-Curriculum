"""BREAK: starter/bugged_engine.py streams plausible speech with the right sampler settings.

Needs your sampling.py and decode.py. Measure it, find the cause, and fix it in place.
"""
import pytest

from bugged_engine import StreamingEngine
from decode import generate
from sampling import Sampler
from toy_tts import EOS, Session, make_sentence

HINT = ("HINT: averages hide it. Replay one sentence and seed on both paths and find the first step at which "
        "they differ. Repeat for several seeds. What do those steps have in common?")


def replay(kind, seed, sampler):
    x = make_sentence(kind, seed)
    ref = generate(Session(x, 0.3), EOS, x.text_tokens, sampler, seed)
    engine = StreamingEngine(sampler, EOS)
    packets = list(engine.stream(Session(x, 0.3), x.text_tokens, seed))
    return ref, engine, packets


@pytest.mark.parametrize("kind", ["normal", "long", "repetitive", "numbers"])
def test_engine_matches_the_reference_path(kind):
    differ = []
    for seed in range(8):
        ref, _, packets = replay(kind, seed, Sampler("code"))
        if sum(packets, []) != ref.codes:
            differ.append(seed)
    assert not differ, f"{kind}: seeds {differ} give other codes than the reference loop. {HINT}"


def test_counters_and_packets():
    for sampler in (Sampler("code"), Sampler("none")):
        ref, engine, packets = replay("normal", 3, sampler)
        assert all(len(p) == 15 for p in packets[:-1]) and 0 < len(packets[-1]) <= 15, \
            "HINT: the fix must keep the packet size that clients rely on."
        assert (engine.steps, engine.fired) == (len(ref.fired), sum(ref.fired)), HINT
        assert engine.max_len_hits == (ref.stop == "max_len")
