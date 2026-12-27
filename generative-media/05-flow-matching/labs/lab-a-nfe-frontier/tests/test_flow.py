"""Path, target, conversions and loss."""
import pytest
import torch

from flow import cfm_loss, interpolate, target_velocity, to_data, to_noise
from toy import exact_field, fit, independent_batches, rng, sample_data, sample_noise

HPATH = "HINT: path contract. t = 0 is noise, t = 1 is data."
HBROAD = "HINT: each row has its own time. Does your t scale rows or columns?"


def test_endpoints_and_target():
    assert interpolate(-0.7, 1.9, 0.0) == pytest.approx(-0.7) and interpolate(-0.7, 1.9, 1.0) == pytest.approx(1.9), HPATH
    slope = (interpolate(-0.7, 1.9, 0.6) - interpolate(-0.7, 1.9, 0.2)) / 0.4
    assert target_velocity(-0.7, 1.9) == pytest.approx(slope), "HINT: the target is the slope of your own path."


def test_worked_conversion():
    assert to_data(0.4, 1.2, 0.25) == pytest.approx(1.3), HPATH
    assert to_noise(0.4, 1.2, 0.25) == pytest.approx(0.1), HPATH


@pytest.mark.parametrize("batch", [2, 5])
def test_conversions_recover_both_ends_with_one_time_per_row(batch):
    x0, x1 = sample_noise(batch, rng(1)), sample_data(batch, rng(2))
    t = torch.linspace(0.1, 0.8, batch)
    x_t, v = interpolate(x0, x1, t), target_velocity(x0, x1)
    for row in range(batch):
        assert torch.allclose(x_t[row], interpolate(x0[row], x1[row], float(t[row]))), HBROAD
    assert torch.allclose(to_data(x_t, v, t), x1, atol=1e-5), HBROAD
    assert torch.allclose(to_noise(x_t, v, t), x0, atol=1e-5), HBROAD


def test_loss_asks_for_the_velocity_at_the_training_point():
    x0, x1, t = sample_noise(2, rng(3)), sample_data(2, rng(4)), torch.tensor([0.2, 0.7])
    calls = []

    def model(x, time):
        calls.append((x, time))
        return torch.zeros_like(x)

    loss = cfm_loss(model, x0, x1, t)
    assert len(calls) == 1, "HINT: one evaluation per training step."
    x, time = calls[0]
    # Knowing the true velocity, the network input must lead back to the data point.
    assert torch.allclose(x + (1 - time[:, None]) * (x1 - x0), x1, atol=1e-5), \
        "HINT: does the network receive the same t that built x_t? Is its input x_t, and not an endpoint?"
    want = sum(float(((x1[i] - x0[i]) ** 2).sum()) for i in range(2)) / 2
    assert float(loss) == pytest.approx(want, rel=1e-5), "HINT: squared norm per row (a sum), then a mean over rows."


def test_crossing_paths_average_out():
    x0, x1 = torch.tensor([[-1.0], [1.0]]), torch.tensor([[1.0], [-1.0]])
    guess = torch.zeros(1, requires_grad=True)
    loss = cfm_loss(lambda x, t: guess.expand(2, 1), x0, x1, torch.tensor([0.5, 0.5]))
    loss.backward()
    assert float(guess.grad) == pytest.approx(0), "HINT: Lesson GM5.2. Two opposite targets meet at one point."
    assert float(loss.detach()) == pytest.approx(4), "HINT: the best possible loss is not 0. Do you know why?"


def test_training_with_your_loss_approaches_the_exact_field():
    model, _ = fit(cfm_loss, independent_batches(256, 0), steps=700)
    x0, x1 = sample_noise(2000, rng(5)), sample_data(2000, rng(6))
    for t in (0.2, 0.5, 0.8):
        x = (1 - t) * x0 + t * x1
        want = exact_field(x, t)
        error = float(((model(x, t) - want) ** 2).sum(1).mean() / (want ** 2).sum(1).mean())
        assert error < 0.3, f"t={t}: relative field error {error:.3f}. HINT: compare your target and x_t with the lesson."
