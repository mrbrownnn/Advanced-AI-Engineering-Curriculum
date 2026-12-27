"""The two losses and who is updated by which step."""
import math

import pytest
import torch

from gan import discriminator_loss, discriminator_step, generator_loss, generator_step, mlp, saturating_loss
from ring import noise, sample_ring


def test_discriminator_loss_values():
    zero = torch.zeros(4, 1)
    assert float(discriminator_loss(zero, zero)) == pytest.approx(math.log(4)), "HINT: minus V at D = 0.5."
    right, wrong = (discriminator_loss(torch.tensor([s]), torch.tensor([-s])) for s in (200.0, -200.0))
    assert float(right) == pytest.approx(0.0) and float(wrong) == pytest.approx(400.0), \
        "HINT: real points want large logits. Work with logits so nothing overflows."
    assert float(discriminator_loss(torch.zeros(2), torch.full((6,), 3.0))) == \
        pytest.approx(math.log(2) + math.log(1 + math.exp(3))), "HINT: two expectations, two averages."


def test_only_one_generator_loss_has_a_gradient_when_the_discriminator_wins():
    def slope(loss):
        logit = torch.tensor([-8.0], requires_grad=True)
        loss(logit).backward()
        return float(logit.grad)
    assert slope(saturating_loss) == pytest.approx(-math.exp(-8), rel=0.01), \
        "HINT: ln(1 - D(G(z))) is flat where D(G(z)) is near 0."
    assert slope(generator_loss) == pytest.approx(-1.0, abs=0.01), \
        "HINT: the same direction, but not flat. Lesson GM1.3, step 2."


def setup():
    torch.manual_seed(0)
    g, d = mlp(4, 2), mlp(2, 1)
    return g, d, torch.optim.SGD(g.parameters(), 0.1), torch.optim.SGD(d.parameters(), 0.1), \
        noise(64, torch.Generator().manual_seed(1))


def snapshot(net):
    return torch.cat([p.detach().flatten().clone() for p in net.parameters()])


def test_each_step_moves_one_player():
    g, d, opt_g, opt_d, z = setup()
    g0, d0 = snapshot(g), snapshot(d)
    assert isinstance(discriminator_step(g, d, opt_d, sample_ring(64, 0), z), float), "HINT: return a float."
    assert all(p.grad is None for p in g.parameters()), "HINT: the discriminator step must not reach the generator."
    d1 = snapshot(d)
    assert not torch.equal(d0, d1) and torch.equal(g0, snapshot(g)), "HINT: only the discriminator moves here."
    generator_step(g, d, opt_g, z)
    assert torch.equal(d1, snapshot(d)) and not torch.equal(g0, snapshot(g)), "HINT: only the generator moves here."


def test_steps_improve_their_own_loss_and_clear_old_gradients():
    g, d, opt_g, opt_d, z = setup()
    real = sample_ring(64, 0)
    losses = [discriminator_step(g, d, opt_d, real, z) for _ in range(30)]
    assert losses[-1] < losses[0], "HINT: the discriminator should get better against a frozen generator."
    losses = [generator_step(g, d, opt_g, z) for _ in range(30)]
    assert losses[-1] < losses[0], "HINT: the generator should fool a frozen discriminator more often."
    for p in d.parameters():
        p.grad = torch.full_like(p, 100.0)
    before = snapshot(d)
    discriminator_step(g, d, opt_d, real, z)
    assert (snapshot(d) - before).abs().max() < 5, "HINT: gradients left by the other step must not be used."
