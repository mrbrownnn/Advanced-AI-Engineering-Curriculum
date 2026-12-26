"""BREAK: starter/bugged_margin.py runs and looks reasonable, but some requests it accepts do not fit.

Compare reserve() with the exact count, sample by sample, and look at the size of the error in
different strata. Fix the file in place.
"""
import bugged_margin


def test_team_margin_covers_its_own_calibration_data():
    samples = [{"stratum": "log", "exact": e, "heuristic": h} for e, h in ((210, 200), (150, 100), (90, 95))]
    samples += [{"stratum": "prose", "exact": e, "heuristic": h} for e, h in ((100, 98), (400, 410))]
    m = bugged_margin.MarginModel().fit(samples)
    short = [(s, m.reserve(s["stratum"], s["heuristic"])) for s in samples if m.reserve(s["stratum"], s["heuristic"]) < s["exact"]]
    assert not short, (f"reserved less than the exact count for {short}. HINT: these are the samples it was fitted on. "
                       "Write down the unit of every quantity in fit() and in reserve().")
    assert m.reserve("prose", 410) <= 420, "HINT: a much larger constant margin hides the problem and wastes context"
