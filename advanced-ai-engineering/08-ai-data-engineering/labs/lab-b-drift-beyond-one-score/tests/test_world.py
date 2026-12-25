"""Lab B: your signals on the provided world, including the identical-P(X) pair."""
import numpy as np

import signals as Sg
from world import sample


def test_identical_px_different_harm():
    ref = sample("concept", 0.0, 40_000, 1)
    edges = Sg.quantile_edges(ref["x"], 10)
    base = Sg.bin_counts(ref["x"], edges)
    a, b = sample("cov_stretch", 1.0, 40_000, 2), sample("mixed", 1.0, 40_000, 2)
    pa, pb = (Sg.psi(Sg.bin_counts(z["x"], edges), base, 0.5) for z in (a, b))
    assert pa == pb and pa > 0.1, "HINT: the pair shares every x value, so an X-only signal must be equal."
    assert not Sg.is_harmful(ref, a) and Sg.is_harmful(ref, b), "HINT: only the labels tell the two apart."


def test_invisible_harm():
    ref, cur = sample("concept", 0.0, 40_000, 3), sample("rare_concept", 0.9, 40_000, 3)
    assert np.array_equal(ref["x"], cur["x"])
    assert Sg.is_harmful(ref, cur), "HINT: harm in 5% of the traffic is still harm."
    assert Sg.slice_errors(cur)["all"][1] - Sg.slice_errors(ref)["all"][1] < 0.05, "HINT: check the aggregate rate."
