"""Contracts against the worked numbers of Lessons 4.1 and 4.4, and against real tensors."""
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from codec_cards import CARDS
from contract import Contract, audit_headline, check_codes, frames_for, from_card, levels_for_bandwidth
from sim_codec import SimCodec

HRATE = "HINT: recompute r from the strides and the resampler before trusting a headline."
HPAD = "HINT: the codec pads on the right. No sample may be lost."


@pytest.mark.parametrize("name,rate,ms,bps,tokens", [
    ("encodec_24khz", Fraction(75), 13.333, 6000.0, 600.0),
    ("dac_44khz", Fraction(44100, 512), 11.610, 7751.953, 775.195),
    ("mimi", Fraction(25, 2), 80.0, 1100.0, 100.0)])
def test_worked_table(name, rate, ms, bps, tokens):
    c = from_card(CARDS[name])
    assert isinstance(c.frame_rate, Fraction) and c.frame_rate == rate, f"{name}: {c.frame_rate}. {HRATE}"
    assert c.frame_ms == pytest.approx(ms, abs=1e-3), "HINT: 1 / r seconds, reported in ms."
    assert c.nominal_bps == pytest.approx(bps, abs=1e-2), "HINT: is log2(K) 10 for every codec?"
    assert c.token_rate == pytest.approx(tokens, abs=1e-3), "HINT: levels times frames per second."


def test_other_contracts():
    c = Contract(48_000, 320, 4, 16, 1024)
    assert (c.frame_rate, c.token_rate, c.nominal_bps) == (150, 600, 6000), HRATE
    assert Contract(24_000, 320, 4, 4, 1000).nominal_bps == pytest.approx(2989.7, abs=0.1), \
        "HINT: a codebook size need not be a power of two (Lesson 4.5)."


def test_all_trained_levels_of_mimi():
    c = from_card(CARDS["mimi"], levels=32)
    assert (c.nominal_bps, c.token_rate) == (4400, 400), "HINT: Guided Practice 4.1 (b)."
    for bad in (0, 33):
        with pytest.raises(ValueError):
            from_card(CARDS["mimi"], levels=bad)


@pytest.mark.parametrize("name,seconds,frames", [
    ("dac_44khz", 10, 862), ("encodec_24khz", 10, 750), ("encodec_24khz", 10.003, 751),
    ("dac_44khz", 10.003, 862), ("mimi", 1, 13), ("mimi", 10.003, 126)])
def test_padded_frame_counts(name, seconds, frames):
    c = from_card(CARDS[name])
    assert frames_for(c, int(seconds * c.sample_rate)) == frames, HPAD


@settings(max_examples=60, deadline=None)
@given(st.sampled_from(sorted(CARDS)), st.integers(1, 50_000))
def test_frame_count_matches_a_code_tensor(name, n):
    c = from_card(CARDS[name])
    codes = SimCodec(CARDS[name]).encode(np.zeros(n))
    assert codes.shape == (1, c.levels, frames_for(c, n)), f"{name}, {n} samples: tensor is {codes.shape}. {HPAD}"
    assert check_codes(c, codes.shape, n) == [], "HINT: a correct tensor has no problems."


def test_empty_clip():
    assert frames_for(from_card(CARDS["mimi"]), 0) == 0, "HINT: nothing in, nothing out."


def test_bandwidth_rule():
    c = from_card(CARDS["encodec_24khz"])
    assert [levels_for_bandwidth(c, b) for b in (1.5, 3, 6, 12, 24)] == [2, 4, 8, 16, 32], "HINT: Lesson 4.4 table."
    assert [levels_for_bandwidth(c, b) for b in (5, 10, 0.1)] == [6, 13, 1], \
        "HINT: a request between supported points delivers less, never more, but at least one level."
    assert levels_for_bandwidth(from_card(CARDS["encodec_24khz"], levels=2), 6) == 8, \
        "HINT: the answer does not depend on how many levels are served now."
    assert levels_for_bandwidth(from_card(CARDS["mimi"]), 1.1) == 8, "HINT: one Mimi index is not 10 bits."
    with pytest.raises(ValueError):
        levels_for_bandwidth(c, 48)


def test_headline_audit():
    found = {n: audit_headline(card, from_card(card)) for n, card in CARDS.items()}
    assert found["encodec_24khz"] == {}, "HINT: this card's headlines are exact."
    assert set(found["dac_44khz"]) == {"frame_rate_hz", "kbps", "compression"}, HRATE
    dac = found["dac_44khz"]
    assert dac["kbps"]["recomputed"] == pytest.approx(7.75195, abs=1e-4), HRATE
    assert dac["kbps"]["rel_error"] == pytest.approx(0.0320, abs=2e-4), "HINT: divide by the recomputed value."
    assert dac["compression"]["recomputed"] == pytest.approx(91.02, abs=0.01), "HINT: PCM is 16-bit mono."
    assert found["mimi"] == {}, "HINT: 349x is within the tolerance of 0.1%."
    wide = audit_headline(CARDS["mimi"], from_card(CARDS["mimi"], levels=32))
    assert set(wide) == {"kbps", "levels", "compression"}, "HINT: compare against the contract you were given."


def test_shape_problems_are_named():
    c = from_card(CARDS["dac_44khz"])
    kinds = lambda shape: [p.split(":")[0].split()[0] for p in check_codes(c, shape, 441_000)]
    assert kinds((1, 9, 862)) == [] and kinds((4, 9, 862)) == [], "HINT: any batch size is fine."
    assert kinds((1, 9, 861)) == ["frames"] and kinds((1, 8, 862)) == ["levels"], "HINT: name the wrong axis."
    assert kinds((1, 862, 9)) == ["levels", "frames"], "HINT: a transposed tensor is wrong on two axes."
    assert kinds((9, 862)) == ["rank"], "HINT: stop after a rank problem."
