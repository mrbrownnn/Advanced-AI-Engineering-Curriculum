"""The calculator, checked against the README worked numbers and against invariants."""
import math
import pathlib

import pytest
from hypothesis import given, settings, strategies as st

from contracts import (TokenContract, ar_steps, bit_rate, flat_passes, frames, fsq_token_id, last_context,
                       load_contracts, nar_passes, pipeline_counts)

C, PIPE = load_contracts(pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "contracts.yaml")
HNAR = "HINT: NAR passes are parallel over time; only Q sets their count."
HGROUP = "HINT: compute frames first, then groups, then add EOS."
HCTX = "HINT: the prompt is attended to at every AR step, and the EOS step sees all generated audio."


@pytest.mark.parametrize("seconds, ar, flat, ctx", [(6, 451, 3600, 675), (10, 751, 6000, 975),
                                                    (20, 1501, 12000, 1725), (60, 4501, 36000, 4725)])
def test_valle_grid(seconds, ar, flat, ctx):
    c = C["valle_g1"]
    assert ar_steps(c, seconds) == ar, HGROUP
    assert nar_passes(c) == 7, HNAR
    assert flat_passes(c, seconds) == flat + 1, "HINT: the flat model emits every token of the grid, then EOS."
    assert last_context(c, 3, seconds) == ctx, HCTX
    assert last_context(c, 3, seconds, text_tokens=40) == ctx + 40, HCTX


def test_grouping_and_low_rate_streams():
    assert [ar_steps(C[f"valle_g{g}"], 10) for g in (1, 2, 4, 8)] == [751, 376, 189, 95], HGROUP
    assert [ar_steps(C[f"valle_g{g}"], 30) for g in (1, 2, 4, 8)] == [2251, 1126, 564, 283], HGROUP
    assert [ar_steps(C[n], 10) for n in ("cosyvoice2", "tadicodec", "vibevoice")] == [251, 64, 76], HGROUP
    assert nar_passes(C["cosyvoice2"]) == 0, HNAR


def test_context_counts_ar_positions_not_frames():
    assert last_context(C["valle_g4"], 3, 10) == 57 + 188, \
        "HINT: with grouping, how many positions does the AR model see for 225 prompt frames?"


def test_bit_rates():
    assert bit_rate(C["valle_g1"]) == 6000 and bit_rate(C["cosyvoice1"]) == 600
    assert bit_rate(C["valle_g8"]) == 6000, "HINT: does grouping change the tokens that are produced?"
    assert bit_rate(C["cosyvoice2"]) == pytest.approx(316.99, abs=0.01), "HINT: bits per token is log2 of V."
    assert bit_rate(C["vibevoice"]) is None, "HINT: a continuous latent has no codebook size."


def test_durations_are_decimal_numbers():
    c = C["cosyvoice2"]
    for tokens in range(1, 400):
        assert frames(c, round(tokens * 0.04, 2)) == tokens, \
            f"{tokens} tokens of 40 ms. HINT: binary floating point times a rate, then a ceiling."


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 6000), st.integers(1, 8), st.integers(1, 8))
def test_group_covers_all_frames_and_no_more(centis, group, books):
    c = TokenContract("x", C["valle_g1"].frame_rate, books, 1024, group)
    t, n = frames(c, centis / 100), ar_steps(c, centis / 100) - 1
    assert (n - 1) * group < t <= n * group, HGROUP
    assert 0 <= t - centis * 75 / 100 < 1, "HINT: a partial frame still needs a token."


@pytest.mark.parametrize("seconds, want", [(10, (250, 500, 240000, 17)), (4, (100, 200, 96000, 7)), (0.6, (15, 30, 14400, 1))])
def test_pipeline_chain(seconds, want):
    got = pipeline_counts(PIPE, seconds)
    assert tuple(got[k] for k in ("tokens", "mel_frames", "samples", "chunks")) == want, \
        "HINT: write the chain tokens -> mel -> samples with each ratio."


def test_pipeline_follows_the_config():
    other = {**PIPE, "token_frame_rate": 50, "mix_ratio": [5, 30]}
    got = pipeline_counts(other, 4)
    assert (got["tokens"], got["mel_frames"], got["samples"], got["chunks"]) == (200, 400, 96000, 7), \
        "HINT: a constant in your code came from one config."


def test_fsq_ids():
    assert fsq_token_id([2, 0, 0, 0, 0, 0, 0, 1], 1) == 2189, "HINT: index j = 0 is the least significant digit."
    assert fsq_token_id([2] * 8, 1) == fsq_token_id([8] * 4, 4) == fsq_token_id([80, 80], 40) == 6560
    ids = {fsq_token_id([a, b], 1) for a in range(3) for b in range(3)}
    assert ids == set(range(9)), "HINT: every level combination must give its own id."
    with pytest.raises(ValueError):
        fsq_token_id([3, 0], 1)
    assert math.isclose(math.log2(3 ** 8), math.log2(9 ** 4))
