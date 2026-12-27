import asyncio

import pytest
from loop import EVENTS, Chunker, Config, Endpointer, run_turn
from services import Profile, Services, Turn
from vclock import run, sleep_ms
from waterfall import stage_ms, turn_ms


def words(*lengths):
    """Reply made of sentences with these word counts."""
    out = []
    for n in lengths:
        out += ["w"] * (n - 1) + ["w."]
    return tuple(out)


SHORT = Turn(1, ((True, 1000),), words(8, 10))


def go(turn=SHORT, profile=Profile(), **config):
    return run(run_turn(turn, Services(profile), Config(**config)))


def test_endpointer_fires_once_at_tau():
    ep = Endpointer(50)
    fired = [ep.push(10 * (i + 1), i in (3, 4)) for i in range(20)]
    assert fired.index(True) == 9 and sum(fired) == 1, \
        "HINT: speech ends at 50 ms, so tau = 50 is reached by the window that ends at 100 ms, and only once."


def test_endpointer_ignores_silence_before_speech():
    ep = Endpointer(50)
    assert not any(ep.push(10 * (i + 1), False) for i in range(50)), "HINT: nobody has spoken yet."


def test_endpointer_restarts_when_the_user_resumes():
    ep = Endpointer(50)
    fired = [ep.push(10 * (i + 1), i in (0, 4)) for i in range(12)]
    assert fired.index(True) == 9, "HINT: each speech window restarts the silence count."


@pytest.mark.parametrize("policy, first", [("sentence", 5), ("clause", 2)])
def test_chunker_needs_the_next_token(policy, first):
    tokens = ["a", "b,", "c", "d", "e.", "f"]
    chunker, out = Chunker(policy), []
    for i, tok in enumerate(tokens):
        done = chunker.push(tok)
        if done:
            out.append((i, done))
    assert out[0] == (first, tokens[:first]), "HINT: release a chunk when the token AFTER the boundary arrives."
    last = chunker.finish()
    assert [t for _, c in out for t in c] + last == tokens, "HINT: every token is spoken exactly once, in order."
    assert chunker.finish() is None, "HINT: nothing is left after finish()."


def test_lesson_budget_is_reproduced():
    trace = go()
    assert turn_ms(trace) == pytest.approx(1440, abs=0.01), \
        f"HINT: Lesson 13.1 gives 1,440 ms for this profile; your stages are {stage_ms(trace)}"
    better = Turn(1, ((True, 1000),), ("w", "w", "w", "w,") + words(8))
    assert turn_ms(go(better, tau_ms=250, chunk_policy="clause")) == pytest.approx(1090, abs=0.01), \
        "HINT: the improved budget of Lesson 13.1 is 1,090 ms."


def test_all_events_in_order_on_one_clock():
    trace = go()
    times = [trace.t.get(e) for e in EVENTS]
    assert None not in times and times == sorted(times), f"HINT: record every event of the turn: {trace.t}"
    assert trace.t["user_end"] == 1000 and trace.t["heard_end"] == pytest.approx(1040), \
        "HINT: user_end is on the device; the server hears that window one network delay later."


def test_network_delay_shows_in_both_directions():
    slow = go(profile=Profile(network_ms=190))
    d = stage_ms(slow)
    assert d["uplink"] == pytest.approx(190) and d["downlink"] == pytest.approx(190), \
        "HINT: if uplink is missing, you started the clock when the server heard the user, not when they stopped."
    assert turn_ms(slow) - turn_ms(go()) == pytest.approx(300), "HINT: 150 ms more each way adds 300 ms."


def test_reply_length_does_not_delay_the_first_sample():
    long = Turn(1, ((True, 1000),), words(8, 200))
    assert turn_ms(go(long)) == pytest.approx(turn_ms(go())), \
        "HINT: TTS must start on the first chunk while the LLM is still writing the rest."


def test_long_first_chunk_streams_out():
    turn = Turn(1, ((True, 1000),), words(30, 5))
    assert stage_ms(go(turn, tts_streaming=False))["ttfa"] == pytest.approx(150 + 30 * 40), \
        "HINT: without streaming the whole chunk is synthesized before its first audio."
    assert stage_ms(go(turn))["ttfa"] == pytest.approx(150), "HINT: send the first audio at once."


def test_whole_reply_is_spoken():
    assert go().audio_ms == pytest.approx(18 * 300), "HINT: every token has 300 ms of audio, in both sentences."


def test_cut_off_is_flagged_and_gets_no_reply():
    turn = Turn(1, ((True, 500), (False, 600), (True, 500)), words(8))
    trace = go(turn)
    assert trace.cut and "asr_final" not in trace.t, "HINT: compare user_end with the end of the user's turn."
    assert not go(turn, tau_ms=700).cut, "HINT: a 600 ms pause is shorter than 700 ms."


@pytest.mark.parametrize("after", [1700, 2000, 2200, 2500, 3200])
def test_cancel_stops_every_stream(after):
    async def scenario():
        services = Services(Profile(tokens_per_s=5))
        task = asyncio.create_task(run_turn(SHORT, services, Config()))
        await sleep_ms(after)
        busy = services.open_streams
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await sleep_ms(1)
        return busy, services.open_streams, len(asyncio.all_tasks())
    busy, left, tasks = run(scenario())
    assert busy >= 1, "the scenario must cancel while a stream is open"
    assert left == 0 and tasks == 1, \
        "HINT: a cancelled turn left an LLM or TTS stream running. Who cancels the child tasks?"


def test_a_failing_stage_stops_the_others():
    class BrokenTTS(Services):
        async def tts(self, turn, tokens, streaming=True):
            raise ConnectionError("TTS is down")
            yield 0.0

    async def scenario():
        services = BrokenTTS(Profile(tokens_per_s=5))
        with pytest.raises(ConnectionError):
            await run_turn(SHORT, services, Config())
        await sleep_ms(1)
        return services.open_streams
    assert run(scenario()) == 0, "HINT: TTS failed, but the LLM still writes a reply that nobody will hear."
