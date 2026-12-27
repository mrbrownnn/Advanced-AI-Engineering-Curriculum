"""Compression ratio on text bytes and on token bytes."""
import zlib

import pytest

from ratios import bytes_per_id, matched_threshold, token_byte_ratio


def test_bytes_per_id():
    assert bytes_per_id(51_865) == bytes_per_id(51_866) == 2, "HINT: see the arithmetic check in §06."
    assert bytes_per_id(200) == 1 and bytes_per_id(70_000) == 3, "HINT: large vocabularies need another byte."


def test_token_ratio_uses_id_bytes():
    ids = [300, 301, 302, 303]
    data = bytes([44, 1, 45, 1, 46, 1, 47, 1])
    assert token_byte_ratio(ids, 51_865) == pytest.approx(8 / len(zlib.compress(data))), \
        "HINT: two bytes per id, low byte first. Not the decimal text of the id."
    ids = [1953, 1250, 1911, 1953, 1953, 1953, 1953]          # here the byte order changes the result
    assert token_byte_ratio(ids, 51_865) == pytest.approx(14 / 17), "HINT: which byte of the id comes first?"
    assert token_byte_ratio([], 51_865) == 0


def test_loops_raise_the_ratio_more_slowly_than_on_text():
    ids = [1000, 2000] * 8
    assert 1.5 < token_byte_ratio(ids, 51_865) < 2.4 < token_byte_ratio(ids * 5, 51_865)


def test_matched_threshold_repeats_the_text_decisions():
    text, tokens = [1.0, 2.0, 2.3, 2.5, 4.0, 8.0], [0.5, 1.0, 1.2, 1.4, 2.0, 5.0]
    assert matched_threshold(text, tokens, 2.4) == pytest.approx(1.3), \
        "HINT: count disagreements at each midpoint between neighbouring token ratios."


def test_matched_threshold_edges():
    assert matched_threshold([3.0, 4.0], [1.0, 2.0], 2.4) == 0.0, "HINT: all strings must fire: go below the minimum."
    assert matched_threshold([1.0, 2.0], [1.0, 2.0], 2.4) == 3.0, "HINT: nothing may fire: go above the maximum."
    # One order conflict: thresholds 1.5 and 3.5 both leave one disagreement.
    assert matched_threshold([1.0, 3.0, 2.0, 5.0], [1.0, 2.0, 3.0, 4.0], 2.4) == 1.5, \
        "HINT: the docstring says which candidate wins a tie, and why."
