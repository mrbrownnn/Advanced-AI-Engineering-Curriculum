import pytest
from fleet_sim import simulate
from slo_capacity import p95, sustainable_rate


def test_p95_is_nearest_rank():
    assert p95(list(range(100, 0, -1))) == 95, "HINT: sort, then take rank ceil(0.95 n)"
    assert p95([3.0, 1.0]) == 3.0
    with pytest.raises(ValueError):
        p95([])


def test_boundary_search():
    lat = lambda rate: [rate * 2] * 20
    got = sustainable_rate(lat, 5.0)
    assert got * 2 <= 5.0 and got == pytest.approx(2.5, abs=0.01), "HINT: return the side that meets the SLO"
    assert sustainable_rate(lat, 0.01) == 0.0
    assert sustainable_rate(lat, 100.0) == 10.0


def test_slo_capacity_is_below_peak_throughput():
    mu = sustainable_rate(lambda r: simulate(r), 8.0)
    peak = 8 / 3.2
    assert 0.5 * peak < mu < peak, "HINT: the SLO bites before the slots saturate"
    assert p95(simulate(mu)) <= 8.0
    assert sustainable_rate(lambda r: simulate(r), 6.0) < mu, "HINT: a tighter SLO means less capacity"
