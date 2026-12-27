"""Pairs, straightness and cost accounting. Needs your LAB A solvers."""
import pytest
import torch

from reflow import break_even_samples, cheapest_nfe, forward_equivalents, generate_pairs, straightness
from toy import Counted, exact_field, rng, sample_noise

HS = "HINT: S sums over dimensions, averages over trajectories, and integrates over time."


def curved(x, t):
    return torch.full_like(x, 2 * t)


def test_pairs_are_start_and_end_of_one_trajectory():
    z0 = sample_noise(6, rng(0))
    field = Counted(lambda x, t: x)
    start, end = generate_pairs(field, z0, 4)
    assert field.nfe == 4, "HINT: the generation cost per pair is the number of Euler steps."
    assert torch.equal(start, z0), "HINT: train on the noise that produced the output, not on fresh noise."
    assert torch.allclose(end, z0 * 1.25 ** 4), "HINT: Euler from your LAB A, on equal steps, to t = 1."


def test_straight_fields_have_zero_s():
    z0 = sample_noise(50, rng(1))
    speed = z0.flip(1) * 3                       # every trajectory has its own constant velocity
    assert straightness(lambda x, t: speed, z0, 8) == pytest.approx(0, abs=1e-8), \
        "HINT: compare each trajectory with its own displacement, not with the average one."


def test_curved_field_has_the_value_you_can_compute_by_hand():
    # v = 2t in each of d dimensions: S = d * integral of (1 - 2t)^2 = d / 3.
    # With N Euler steps the sum is d * (1 - 1 / N^2) / 3.
    for dim in (1, 2):
        for steps in (2, 32):
            got = straightness(curved, torch.zeros(5, dim), steps)
            assert got == pytest.approx(dim * (1 - 1 / steps ** 2) / 3, rel=1e-4), f"dim={dim}, steps={steps}. {HS}"


def test_s_follows_the_trajectory():
    # v = x from 1, two steps: states 1, 1.5, 2.25; velocities 1 and 1.5; displacement 1.25.
    assert straightness(lambda x, t: x, torch.ones(3, 1), 2) == pytest.approx(0.0625), \
        "HINT: evaluate the field at the states that the solver visits, not on the straight chord."


def test_independent_pairing_gives_a_curved_field():
    assert straightness(exact_field, sample_noise(1000, rng(2))) > 0.5, "HINT: LAB A's exact field is far from straight."


def test_cost_ledger_matches_the_lesson():
    total = forward_equivalents(200_000, 32, 50_000, 128)
    assert total == 25_600_000, "HINT: do not forget the batch size, or the backward pass."
    assert forward_equivalents(10, 2, 0, 128) == 20 and forward_equivalents(0, 32, 5, 2, step_cost=4) == 40
    assert break_even_samples(total, 32, 4) == 914_286, "HINT: evaluations saved per sample; round up to a whole sample."
    assert break_even_samples(100, 4, 4) is None and break_even_samples(100, 2, 4) is None, \
        "HINT: a model that is not cheaper to serve never repays its training."


def test_cheapest_nfe():
    curve = {32: 0.10, 1: 0.90, 4: 0.12, 2: 0.30, 8: 0.13}
    assert cheapest_nfe(curve, 0.12) == 4, "HINT: smallest NFE that meets the limit. The limit itself is acceptable."
    assert cheapest_nfe(curve, 0.05) is None, "HINT: do not return the best of the unacceptable settings."
