import math

import numpy as np
import pytest

import ledger
from sim import Config, Event, Exposure, draw_logs

EXPS = [Exposure(t, "u", "code", 0.0) for t in ("a", "b", "c")]


def ev(t, kind, at, ingest=None):
    return Event(t, kind, at, at if ingest is None else ingest)


def test_every_exposure_has_one_row_including_silent_ones():
    rows = ledger.build_ledger(EXPS, [ev("a", "up", 1)], 10)
    assert [r.trace_id for r in rows] == ["a", "b", "c"], "HINT: the denominator is the exposure log."
    assert [r.thumb for r in rows] == ["up", None, None]


def test_late_ingestion_is_invisible_at_close():
    evs = [ev("a", "down", 1, ingest=20), ev("b", "up", 1, ingest=2), ev("c", "regenerate", 1, ingest=20)]
    rows = ledger.build_ledger(EXPS, evs, 10)
    assert [r.thumb for r in rows] == [None, "up", None], "HINT: what could you have read at close time?"
    assert not rows[2].regenerated, "HINT: every event kind arrives asynchronously."


@pytest.mark.parametrize("order", [1, -1])
def test_latest_action_wins_and_redelivery_is_harmless(order):
    evs = [ev("a", "down", 2, ingest=3), ev("a", "up", 1, ingest=4), ev("a", "up", 1, ingest=8),
           ev("zzz", "down", 1)][::order]
    rows = ledger.build_ledger(EXPS, evs, 10)
    assert len(rows) == 3 and rows[0].thumb == "down", (
        "HINT: arrival order is not action order, and unknown traces have no denominator.")


def test_missing_fraction():
    evs = [ev("a", "up", 1, ingest=2), ev("b", "down", 1, ingest=30), ev("c", "regenerate", 1, ingest=30)]
    assert ledger.missing_at_close(EXPS, evs, 10) == pytest.approx(0.5), "HINT: thumbed exposures only."
    assert ledger.missing_at_close(EXPS, [], 10) == 0.0


def test_lesson_39_1_numbers():
    a = ledger.rates(50_000, 540, 660)
    b = ledger.rates(50_000, 1_500, 900)
    assert (a["share_up"], a["r_down"], a["r_resp"]) == pytest.approx((0.45, 0.0132, 0.024)), "HINT: Lesson 39.1."
    assert (b["share_up"], b["r_down"], b["r_resp"]) == pytest.approx((0.625, 0.018, 0.048)), "HINT: Lesson 39.1."
    g = ledger.rates(30_000, 360, 540)
    assert (g["share_up"], g["r_up"], g["r_down"], g["r_resp"]) == pytest.approx((0.40, 0.012, 0.018, 0.030))
    assert math.isnan(ledger.rates(10, 0, 0)["share_up"]), "HINT: no responders, no share."
    with pytest.raises(ValueError):
        ledger.rates(3, 2, 2)


def test_regenerate_gap_differs_by_slice():
    exps, evs, truth = draw_logs(Config(), 12_000, np.random.default_rng(3))
    rows = ledger.build_ledger(exps, evs, float("inf"))
    assert ledger.regen_gap(rows, truth, "code") > 0.10, "HINT: compare two conditional rates."
    assert abs(ledger.regen_gap(rows, truth, "creative")) < 0.05, "HINT: stay inside the stratum."
    with pytest.raises(ValueError):
        ledger.regen_gap(rows, {}, "code")
