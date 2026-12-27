import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from lengths import achieved_ratio, fs2_frames, matcha_frames, vits_frames, zero_share

EX = [2.3, 1.1, 0.4, 3.0]
logs = st.lists(st.floats(-2.0, 3.5), min_size=1, max_size=25)
controls = st.sampled_from([0.5, 0.8, 1.0, 1.2, 1.5, 2.0])


def test_lesson_examples():
    order = "HINT: check whether you scale before or after rounding, and which way you round."
    assert [fs2_frames(EX, c).tolist() for c in (1.0, 1.2, 0.8)] == [[9, 2, 0, 19], [10, 2, 0, 22], [7, 1, 0, 15]], order
    assert [vits_frames(EX, c).tolist() for c in (1.0, 1.2, 0.8)] == [[10, 4, 2, 21], [12, 4, 2, 25], [8, 3, 2, 17]], order
    assert matcha_frames(EX, 1.0).tolist() == [10, 4, 2, 21], order
    assert matcha_frames(EX, 1.2).tolist() == [12, 5, 3, 24], "HINT: Lesson 8.5 cuts the last symbol at 44 frames."


@settings(deadline=None)
@given(logs, controls)
def test_fs2_never_exceeds_the_request(x, c):
    base, got = fs2_frames(x, 1.0), fs2_frames(x, c)
    assert got.sum() <= c * base.sum() + 1e-9, "HINT: truncation only removes frames."
    assert (got[base == 0] == 0).all(), "HINT: no control value brings a dropped symbol back."


@settings(deadline=None)
@given(logs, controls)
def test_vits_never_drops_a_symbol(x, c):
    assert vits_frames(x, c).min() >= 1, "HINT: a positive duration rounded up is at least 1."


@settings(deadline=None)
@given(logs, controls)
def test_matcha_path_total_and_error(x, c):
    want = np.array([math.ceil(math.exp(v)) * c for v in x])
    got = matcha_frames(x, c)
    assert got.sum() == max(1, int(round(want.sum(), 9))), "HINT: the total is the truncated sum."
    ends = np.abs(np.cumsum(got) - np.cumsum(want))
    assert (ends <= 1 + 1e-6).all(), "HINT: rounding acts on cumulative ends, so the error must not grow."


def test_matcha_can_drop_a_symbol_when_fast():
    assert matcha_frames([0.0] * 6, 0.5).tolist() == [1, 0, 1, 0, 1, 0], "HINT: ends 0.5, 1.0, 1.5, ... count frames below."
    assert matcha_frames([0.0], 0.5).tolist() == [1], "HINT: at least one frame in total."


def test_ratios_pool_all_sentences():
    data = [np.log([9.4, 1.4]), np.log([0.6])]                       # 12 and 1 frames at scale 1
    assert achieved_ratio(vits_frames, data, 2.0) == pytest.approx(24 / 13), "HINT: sum first, then divide."
    data = [EX, [0.0, 0.0]]
    assert zero_share(fs2_frames, data, 1.0) == pytest.approx(3 / 6), "HINT: count symbols in all sentences."
    assert achieved_ratio(fs2_frames, data, 1.2) == pytest.approx(34 / 30), "HINT: actual frames, not the float request."
