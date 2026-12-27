"""Hand arithmetic and the stage timer. No test depends on real time."""
import pytest

from latency import blocking_rate, call_time, max_rate, prefix_tokens, quantile, smallest_chunk, timed_call


def test_prefix():
    assert prefix_tokens(1, 224, 14, 20) == 276, "HINT: Lesson WM4.3, worked example."
    assert prefix_tokens(2, 224, 14, 20, 3) == 535, "HINT: a second camera repeats the image tokens, not the text."
    with pytest.raises(ValueError):
        prefix_tokens(1, 224, 15, 20)


def test_worked_example():
    h = "HINT: Lesson WM4.4, worked example, in seconds."
    assert call_time(10, 50, 15, 7, 1) == 165 and call_time(10, 50, 15, 7, 8) == 900, h
    assert round(max_rate(0.165, 1), 1) == 6.1 and round(max_rate(0.9, 8), 1) == 8.9, h
    assert round(blocking_rate(0.9, 8, 10), 1) == 4.7 and round(blocking_rate(0.14, 8, 10), 1) == 8.5, h


@pytest.mark.parametrize("hz", [2, 5, 6, 7, 8, 8.6, 9, 9.5])
def test_smallest_chunk_is_enough_and_smallest(hz):
    n = smallest_chunk(0.010, 0.050, 0.015, 7, hz)
    assert max_rate(call_time(0.010, 0.050, 0.015, 7, n), n) >= hz - 1e-9, "HINT: this chunk is still too slow."
    assert n == 1 or max_rate(call_time(0.010, 0.050, 0.015, 7, n - 1), n - 1) < hz, "HINT: a smaller chunk would do."


def test_chunking_has_a_ceiling():
    assert smallest_chunk(0.010, 0.050, 0.015, 7, 10) is None, \
        "HINT: at 10 Hz each action has 100 ms. How long do its own tokens take?"


def test_nearest_rank():
    v = [5, 1, 4, 2, 3, 6, 7, 8, 9, 100]
    assert quantile(v, 0.5) == 5 and quantile(v, 0.9) == 9 and quantile(v, 0.95) == 100, \
        "HINT: sort, then take the value whose rank is q * n, rounded up."
    assert quantile(range(1, 101), 0.95) == 95 and quantile([3], 0.5) == 3, "HINT: ranks start at 1."


class Fake:
    """Each method moves the clock by a known amount."""
    COST = {"capture": 3, "preprocess": 5, "prefill": 50, "decode_token": 2, "head": 40}

    def __init__(self):
        self.now, self.log = 100.0, []

    def _do(self, name, result):
        self.now += self.COST[name]
        self.log.append(name)
        return result

    def capture(self): return self._do("capture", "frames")

    def preprocess(self, frames):
        assert frames == "frames"
        return self._do("preprocess", "patches")

    def prefill(self, patches):
        assert patches == "patches"
        return self._do("prefill", {"state": 1})

    def decode_token(self, state): return self._do("decode_token", 0)

    def head(self, state, chunk):
        self.chunk = chunk
        return self._do("head", None)


def test_timer_covers_the_whole_call():
    m = Fake()
    got = timed_call(m, "tokens", 4, 7, lambda: m.now)
    assert m.log.count("decode_token") == 28, "HINT: one pass per dimension per action."
    assert got == {"capture": 3, "preprocess": 5, "prefill": 50, "action": 56, "total": 114}, \
        "HINT: timing only the model leaves out capture and preprocessing."


def test_timer_for_a_head():
    m = Fake()
    got = timed_call(m, "head", 4, 7, lambda: m.now)
    assert m.log == ["capture", "preprocess", "prefill", "head"] and m.chunk == 4, "HINT: one head call per chunk."
    assert got["action"] == 40 and got["total"] == 98
    with pytest.raises(ValueError):
        timed_call(m, "parallel", 4, 7, lambda: m.now)


def test_stages_add_up_when_the_clock_itself_costs_time():
    m = Fake()

    def clock():
        m.now += 1
        return m.now
    got = timed_call(m, "head", 2, 7, clock)
    assert sum(got[s] for s in ("capture", "preprocess", "prefill", "action")) == got["total"], \
        "HINT: the end of one stage and the start of the next are the same reading."
