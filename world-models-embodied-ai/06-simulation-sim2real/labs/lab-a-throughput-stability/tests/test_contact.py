"""Forces, the step, and the stability limit."""
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from contact import G, contact_forces, natural_frequency, scene_stable_dt, substep
from scene import HOP, energy, hop, rest_heights, rest_test

HPAIR = "HINT: a contact force acts on two blocks, with opposite signs."
HBOUND = "HINT: which eigenvalue of the one-step map leaves the unit circle, and for which mode first?"


def arr(*x):
    return np.array([x], float)


def test_worked_example_frequencies():
    assert natural_frequency(1e4, 0.1) == pytest.approx(316.23, abs=0.01), "HINT: Lesson WM6.1, worked example."
    assert scene_stable_dt([0.1], 1e4) == pytest.approx(6.3246e-3, rel=1e-4), HBOUND
    assert scene_stable_dt([0.1], 2e4) == pytest.approx(4.4721e-3, rel=1e-4), HBOUND


def test_contact_forces_by_hand():
    f = contact_forces(arr(-0.001, -0.003, 0.5), arr(0.0, -0.1, 0.0), 1000.0, 5.0)
    assert f[0] == pytest.approx([1.0, 2.5, 0.0]), \
        "HINT: penetration and its rate are relative to the block below, and an open contact pushes with 0."
    moving = contact_forces(arr(-0.001, -0.003), arr(-0.1, -0.1), 1000.0, 5.0)
    assert moving[0] == pytest.approx([1.5, 2.0]), "HINT: two blocks falling together do not damp each other."
    leaving = contact_forces(arr(-0.001), arr(10.0), 1000.0, 5.0)
    assert leaving[0, 0] == 0, "HINT: a block that leaves quickly is not pulled back by the ground."
    above = contact_forces(arr(0.001), arr(-10.0), 1000.0, 5.0)
    assert above[0, 0] == 0, "HINT: damping acts only while the contact is closed."


def test_free_fall_uses_the_new_velocity():
    z0, v0 = arr(1.0), arr(0.0)
    z, v = substep(z0, v0, 0.1, np.array([2.0]), 1e4, 0.0)
    assert v[0, 0] == pytest.approx(-0.1 * G)
    assert z[0, 0] == pytest.approx(1 - 0.01 * G), "HINT: semi-implicit means position moves with which velocity?"
    assert z0[0, 0] == 1.0 and v0[0, 0] == 0.0, "HINT: the inputs must not change."
    assert substep(z0, v0, 0.1, np.array([2.0]), 1e4, 0.0, arr(2.0 * G))[1][0, 0] == pytest.approx(0, abs=1e-12), \
        "HINT: push is a force in newtons."


def test_contacts_conserve_momentum_and_rest_is_rest():
    masses = np.array([0.1, 0.3, 0.7])
    z, v = arr(-0.001, -0.002, -0.004), arr(0.1, -0.2, 0.0)
    ground = contact_forces(z, v, 1e4, 2.0)[0, 0]
    _, new = substep(z, v, 1e-3, masses, 1e4, 2.0)
    change = ((new - v)[0] * masses).sum()
    assert change == pytest.approx((ground - masses.sum() * G) * 1e-3), HPAIR
    rest = rest_heights(masses, 1e4)[None]
    z, v = substep(rest, np.zeros_like(rest), 1e-3, masses, 1e4, 2.0)
    assert np.abs(v).max() < 1e-12, "HINT: at rest each contact carries exactly the weight above it."


def test_environments_do_not_interact():
    rng = np.random.default_rng(0)
    z, v, masses = rng.uniform(-0.01, 0.01, (5, 3)), rng.normal(size=(5, 3)), np.array([0.1, 0.2, 0.3])
    batch = substep(z, v, 1e-3, masses, 1e4, 1.0)
    for i in range(5):
        one = substep(z[i:i + 1], v[i:i + 1], 1e-3, masses, 1e4, 1.0)
        assert np.allclose(batch[0][i], one[0][0]) and np.allclose(batch[1][i], one[1][0]), \
            "HINT: axis 0 is environments, axis 1 is blocks."


@settings(max_examples=12, deadline=None, derandomize=True)
@given(st.lists(st.floats(0.05, 5.0), min_size=1, max_size=4), st.floats(0.0, 1.5))
def test_limit_separates_bounded_from_growing(masses, zeta):
    k = 1e4
    c = 2 * zeta * np.sqrt(k * min(masses))
    limit = scene_stable_dt(masses, k, c)
    assert rest_test(0.97 * limit, masses, k, c, steps=1500) < 1e4, f"grows below your limit. {HBOUND}"
    assert rest_test(1.03 * limit, masses, k, c, steps=1500) > 1e4, f"still bounded above your limit. {HBOUND}"


def test_energy_audit_closes_at_a_fine_step():
    r = hop([[0.0, 0.5, 0.0]], 1e-5, seconds=0.4)
    missing = r["e_end"] - r["e_start"] - r["work"] + r["loss"]
    assert abs(missing[0]) < 1e-3 * r["e_start"][0], \
        "HINT: with a tiny step, work and damping explain the energy. Check signs and the damping term in the force."
    assert energy(arr(1.0), arr(2.0), np.array([HOP["mass"]]), 1e4)[0] == pytest.approx(0.1 * (2 + G))
