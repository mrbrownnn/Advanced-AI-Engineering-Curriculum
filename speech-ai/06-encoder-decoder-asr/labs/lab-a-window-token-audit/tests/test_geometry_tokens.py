"""Window geometry and special-token ids. Exact arithmetic."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from geometry import WINDOW_SAMPLES, check_features, pad_or_trim, plan_windows
from tokens import build_prefix, build_table, parse_segments, timestamp_id
from toy_checkpoint import language_codes

OLD, NEW = (lambda: build_table(language_codes(99))), (lambda: build_table(language_codes(100)))
HORDER = "HINT: write the order of special tokens from Lesson 6.2 on paper and count."


@pytest.mark.parametrize("n", [1, 80_000, WINDOW_SAMPLES, WINDOW_SAMPLES + 160])
def test_pad_or_trim_is_always_one_window(n):
    x = np.arange(1, n + 1, dtype=np.float32)
    y = pad_or_trim(x)
    keep = min(n, WINDOW_SAMPLES)
    assert y.shape == (WINDOW_SAMPLES,) and y.dtype == x.dtype, "HINT: one fixed length for every clip."
    assert np.array_equal(y[:keep], x[:keep]) and not y[keep:].any(), "HINT: keep the start; pad the end."


@pytest.mark.parametrize("seconds,positions,padding", [(2, 100, 28 / 30), (5, 250, 1 - 250 / 1500), (12.6, 630, 0.58)])
def test_worked_clip_lengths(seconds, positions, padding):
    (w,) = plan_windows(round(seconds * 16_000))
    assert w.real_positions == positions, "HINT: one encoder position is 20 ms of audio."
    assert w.padding_fraction == pytest.approx(padding), "HINT: padding is a share of the 30 s window."


def test_a_clip_just_over_30_s():
    plan = plan_windows(480_160)
    assert [w.real_positions for w in plan] == [1500, 1], "HINT: 10 ms of audio still needs a window."
    assert plan[1].start == WINDOW_SAMPLES and plan[1].real_samples == 160
    assert len(plan_windows(480_000)) == 1 and plan_windows(0) == [], "HINT: check both edges."
    assert len(plan_windows(3600 * 16_000)) == 120


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 3_000_000))
def test_plan_covers_the_file_once(n):
    plan = plan_windows(n)
    assert sum(w.real_samples for w in plan) == n, "HINT: every sample belongs to exactly one window."
    assert all(b.start == a.start + a.real_samples for a, b in zip(plan, plan[1:]))
    for w in plan:
        assert (w.real_positions - 1) * 320 < w.real_samples <= w.real_positions * 320, "HINT: round up."


def test_feature_check_names_both_shapes():
    check_features(np.zeros((80, 3000)), 80)
    for shape, bins in (((80, 3000), 128), ((128, 3000), 80), ((80, 2999), 80), ((3000, 80), 80)):
        with pytest.raises(ValueError) as e:
            check_features(np.zeros(shape), bins)
        assert str(shape[1]) in str(e.value) and str(bins) in str(e.value), "HINT: say expected and actual."


def test_ids_of_the_99_language_checkpoint():
    t = OLD()
    assert (t.eot, t.sot, t.languages["en"]) == (50257, 50258, 50259), HORDER
    assert (t.translate, t.transcribe, t.startoflm, t.startofprev, t.nospeech, t.notimestamps) == \
        (50358, 50359, 50360, 50361, 50362, 50363), HORDER
    assert (t.timestamp_begin, t.vocab) == (50364, 51865), HORDER


def test_ids_of_the_100_language_checkpoint():
    t = NEW()
    assert (t.transcribe, t.notimestamps, t.timestamp_begin, t.vocab) == (50360, 50364, 50365, 51866), HORDER
    assert t.languages["en"] == 50259 and t.languages["x99"] == OLD().translate, \
        "HINT: the extra language takes an id that meant something else before."


@settings(max_examples=30, deadline=None)
@given(st.integers(1, 200), st.integers(10, 60_000))
def test_ids_for_any_checkpoint(n_languages, n_bpe):
    t = build_table(language_codes(n_languages), n_bpe)
    assert t.timestamp_begin - t.sot == 1 + n_languages + 6, HORDER
    assert t.vocab == n_bpe + 2 + n_languages + 6 + 1501, HORDER
    assert timestamp_id(t, 30.0) == t.vocab - 1, "HINT: the last timestamp is the last id."


def test_timestamp_ids():
    assert timestamp_id(OLD(), 2.48) == 50488 and timestamp_id(NEW(), 2.48) == 50489
    t = OLD()
    assert [timestamp_id(t, k / 50) - t.timestamp_begin for k in range(1501)] == list(range(1501)), \
        "HINT: some grid times are slightly below their exact value as floats."
    for bad in (-0.02, 30.02, 1.005):
        with pytest.raises(ValueError):
            timestamp_id(t, bad)


def test_prefix():
    t = OLD()
    assert build_prefix(t, "en") == [50258, 50259, 50359], "HINT: sot, language, task."
    assert build_prefix(t, "en", timestamps=False)[-1] == t.notimestamps
    assert build_prefix(t, "x01", "translate")[1:] == [50260, 50358]
    assert build_prefix(t, "en", previous=[]) == build_prefix(t, "en"), "HINT: no text, no startofprev."
    p = build_prefix(t, "en", previous=list(range(500)))
    assert len(p) == 227 and p[0] == t.startofprev and p[1:224] == list(range(277, 500)), \
        "HINT: Lesson 6.2, context budget. Which end of the old text is closest to the new audio?"
    for args in (("zz",), ("en", "summarize")):
        with pytest.raises(ValueError):
            build_prefix(t, *args)


def test_parse_segments():
    t = NEW()
    ts = lambda s: timestamp_id(t, s)
    ids = [ts(0.0), 5, 6, ts(2.48), ts(2.48), 7, ts(4.0), ts(4.5), 8, 9, t.eot, ts(9.0)]
    got = [(s.start, s.end, s.text_ids) for s in parse_segments(ids, t.timestamp_begin, t.eot)]
    assert got == [(0.0, 2.48, (5, 6)), (2.48, 4.0, (7,))], \
        "HINT: a timestamp opens or closes a segment. The unfinished one at the end is dropped."
    shifted = parse_segments(ids, 50364, t.eot)
    assert [(s.start, s.end) for s in shifted] == [(0.02, 2.5), (2.5, 4.02)], \
        "HINT: use the timestamp_begin you were given."
    noisy = [ts(1.0), 5, t.transcribe, 6, ts(2.0)]
    assert parse_segments(noisy, t.timestamp_begin, t.eot)[0].text_ids == (5, 6), "HINT: text ids are below eot."
