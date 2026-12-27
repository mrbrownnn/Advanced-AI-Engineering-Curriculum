"""Throughput accounting with a fake clock, the knee, and the search. No real time is measured."""
import pytest

from sweep import STAGES, decimation, find_instability_dt, integrator_energy, knee, rho, time_stages


def test_worked_example_throughput():
    assert decimation(0.02, 0.005) == 4 and decimation(0.02, 0.0001) == 200, "HINT: round, then check."
    assert rho(4096, 0.02, 0.02) == pytest.approx(4096), "HINT: Lesson WM6.1, worked example."
    assert rho(1, 0.02, 0.04) == pytest.approx(0.5), "HINT: slower than real time is below 1."
    for dt in (0.003, 0.05):
        with pytest.raises(ValueError):
            decimation(0.02, dt)


class FakeScene:
    """Each stage advances a fake clock by a known time. The first two steps are slow."""

    def __init__(self):
        self.now, self.steps, self.log = 0.0, 0, []

    def spend(self, name, seconds):
        self.log.append(name)
        self.now += seconds * (100 if self.steps < 2 else 1)

    def observe(self):
        self.spend("observe", 1.0)
        return "obs"

    def policy(self, obs):
        assert obs == "obs", "HINT: the policy acts on what observe() returned."
        self.spend("policy", 2.0)
        return "action"

    def physics(self, action):
        assert action == "action", "HINT: physics takes the policy's action."
        self.spend("physics", 4.0 + self.steps % 2)

    def reset_done(self):
        self.spend("reset", 0.5)
        self.steps += 1


def test_stage_timing():
    fake = FakeScene()
    got = time_stages(fake, fake.policy, steps=4, warmup=2, clock=lambda: fake.now)
    assert fake.log == list(STAGES) * 6, "HINT: warmup steps run too, and every step has all four stages."
    assert got == pytest.approx({"observe": 1.0, "policy": 2.0, "physics": 4.5, "reset": 0.5}), \
        "HINT: exclude warmup, then average over the measured steps."


def test_knee():
    ns = [1, 10, 100, 1000]
    assert knee(ns, [5, 50, 500, 5000]) is None, "HINT: perfectly linear growth has no knee."
    assert knee(ns, [5, 50, 100, 110]) == 10, "HINT: rho still doubles from 10 to 100, but N grew tenfold."
    assert knee([1, 2, 4], [100, 180, 200]) == 2, "HINT: the slope needs both logarithms."
    assert knee([1, 10, 100], [1, 4, 8]) == 10, "HINT: growing fourfold over a decade is slope 0.6, not 0.4."


def test_search_brackets_a_known_limit():
    seen = []

    def unstable(dt):
        seen.append(dt)
        return dt > 0.00632

    got = find_instability_dt(unstable, 1e-4, 1e-1, rel_tol=1e-3)
    assert 0.00632 < got <= 0.00632 * 1.001, "HINT: return the unstable side of the final bracket."
    assert len(seen) < 40, "HINT: halve the bracket, do not scan."
    for low, high in ((0.01, 0.1), (1e-4, 1e-3)):
        with pytest.raises(ValueError):
            find_instability_dt(unstable, low, high)


def test_integrator_energy():
    assert integrator_energy(1.0, 1.5, 0.75, 0.25) == pytest.approx(0.0), "HINT: work adds energy, damping removes it."
    assert integrator_energy(1.0, 3.0, 0.5, 0.5) == pytest.approx(2.0)
