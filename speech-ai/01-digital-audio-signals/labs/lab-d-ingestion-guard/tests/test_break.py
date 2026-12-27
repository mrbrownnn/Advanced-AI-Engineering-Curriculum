"""BREAK: starter/bugged_ingest.py runs, passes every guard rule, and returns the wrong audio.

Measure it, find the cause, and fix it in place.
"""
import numpy as np
import pytest

import bugged_ingest
from bugged_ingest import IngestService
from corpus import FS, clean_clip, convert
from signals import to_int16

HINT = ("HINT: Incident 01.1, step 3. Replay the same file through this service and through a "
        "whole-file conversion, then ask WHERE the two arrays differ.")


def source_file(rate):
    x = clean_clip(np.random.default_rng(5), syllables=9).x
    return to_int16(convert(x, FS, rate))


@pytest.mark.parametrize("rate", [44100, 48000, 22050, 8000])
def test_matches_whole_file_conversion(rate):
    raw = source_file(rate)
    y, want = IngestService().ingest(raw, rate), convert(raw / 32768, rate, FS)
    assert y.shape == want.shape, "HINT: the output length was right before. Keep it."
    diff = np.abs(y - want).max()
    assert diff < 1e-3, f"{rate} Hz: largest difference {diff:.3f}. {HINT}"


def test_result_does_not_depend_on_the_block_size():
    raw = source_file(44100)
    a, b = IngestService(1.0).ingest(raw, 44100), IngestService(0.25).ingest(raw, 44100)
    assert np.abs(a - b).max() < 1e-3, HINT


def test_stereo_is_averaged():
    raw = source_file(48000)
    two = np.stack([raw, np.zeros_like(raw)], axis=1)
    assert np.allclose(IngestService().ingest(two, 48000), IngestService().ingest(raw, 48000) / 2), \
        "HINT: the declared downmix is (L + R) / 2."


def test_memory_stays_bounded(monkeypatch):
    seen = []

    def spy(x, *args, **kwargs):
        seen.append(len(x))
        return convert(x, *args, **kwargs)

    monkeypatch.setattr(bugged_ingest, "convert", spy)
    raw = source_file(44100)
    IngestService(0.5).ingest(raw, 44100)
    assert max(seen) < 0.75 * 44100, "HINT: files can be hours long. The fix must not convert the whole file at once."
