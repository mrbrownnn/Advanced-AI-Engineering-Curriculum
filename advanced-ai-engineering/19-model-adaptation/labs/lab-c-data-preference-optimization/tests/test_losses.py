import math

import pytest
import torch

from losses import (dpo_grad_wrt_chosen, dpo_loss, grpo_advantages, grpo_loss, loss_share, masked_mean_loss, mean_kl,
                    response_mask, sequence_logprob, token_logprobs)

HALIGN = "HINT: logits at position t predict the token at t + 1. Write out a four-token example."


def random_batch(seed=0, n=3, t=6, vocab=9):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, t, vocab, generator=g, dtype=torch.float64), torch.randint(0, vocab, (n, t), generator=g)


def test_token_logprobs_alignment():
    logits, ids = random_batch()
    got = token_logprobs(logits, ids)
    assert got.shape == (3, 5), HALIGN
    probs = logits[1, 2].softmax(-1)
    assert math.isclose(got[1, 2].item(), math.log(probs[ids[1, 3]]), abs_tol=1e-5), HALIGN


def test_response_mask_by_hand():
    # ids: P P P R R E      P R E . . .
    assert response_mask([3, 1], [6, 3], 6).tolist() == [[0, 0, 1, 1, 1], [1, 1, 0, 0, 0]], \
        f"{HALIGN} The first response token and the EOS both carry loss. Padding does not."


def test_masked_loss_moves_only_the_right_logits():
    logits, ids = random_batch()
    logits.requires_grad_()
    masked_mean_loss(logits, ids, response_mask([3, 2, 1], [6, 5, 3], 6)).backward()
    active = (logits.grad.abs().sum(-1) > 0).int().tolist()
    assert active == [[0, 0, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]], HALIGN


def test_masked_loss_is_a_token_mean():
    logits, ids = torch.zeros(2, 6, 8), torch.zeros(2, 6, dtype=torch.long)
    assert masked_mean_loss(logits, ids, response_mask([1, 1], [6, 2], 6)).item() == pytest.approx(math.log(8)), \
        "HINT: uniform logits over 8 tokens cost log 8 per token, however many tokens are masked."


def two_level_logits(per_token_loss, vocab=50):
    """Logits that give target token 0 the wanted loss at every position."""
    p = torch.exp(-torch.tensor(per_token_loss, dtype=torch.float64))
    rest = torch.log((1 - p) / (vocab - 1))
    logits = rest[:, None].repeat(1, vocab)
    logits[:, 0] = torch.log(p)
    return torch.cat([logits, torch.zeros(1, vocab, dtype=torch.float64)])[None]


def test_loss_share_worked_example():
    logits, ids = two_level_logits([1.0] * 900 + [9.0] * 100), torch.zeros(1, 1001, dtype=torch.long)
    response = response_mask([901], [1001], 1001)
    share = loss_share(logits, ids, response, torch.ones(1, 1000))
    assert share == pytest.approx(0.5, abs=1e-4), f"{share}. HINT: Lesson 19.4: 10% of the tokens, 50% of the loss."
    assert loss_share(logits, ids, response, response) == pytest.approx(1), "HINT: with the prompt masked nothing else is left."


def test_sequence_logprob_is_a_sum():
    logits, ids = torch.zeros(1, 5, 4), torch.zeros(1, 5, dtype=torch.long)
    assert sequence_logprob(logits, ids, response_mask([2], [5], 5)).tolist() == pytest.approx([-3 * math.log(4)]), \
        "HINT: three response tokens at probability 1/4 each."


def t(*x):
    return torch.tensor(x, dtype=torch.float64)


def test_dpo_worked_numbers():
    assert dpo_loss(t(-5), t(-7), t(-5), t(-7), 0.1).item() == pytest.approx(math.log(2)), \
        "HINT: with policy = reference the margin is 0, even if the policy already prefers the chosen answer."
    # h_w = +2, h_l = -1
    assert dpo_loss(t(-3), t(-8), t(-5), t(-7), 0.1).item() == pytest.approx(0.554, abs=5e-4), \
        "HINT: Lesson 19.5: z = 0.1 x 3.0. Check the sign of the rejected log ratio."
    assert dpo_loss(t(-1000), t(0), t(0), t(0), 1.0).item() == pytest.approx(1000), "HINT: log(sigmoid(z)) underflows. Use a stable form."


def test_dpo_gradient_matches_autograd():
    g = torch.Generator().manual_seed(1)
    pc, pr, rc, rr = (torch.randn(6, generator=g, dtype=torch.float64) * 5 for _ in range(4))
    for beta in (0.1, 2.0):
        pc.requires_grad_()
        auto, = torch.autograd.grad(dpo_loss(pc, pr, rc, rr, beta), pc)
        mine = dpo_grad_wrt_chosen(pc.detach(), pr, rc, rr, beta)
        assert torch.allclose(mine, auto), "HINT: chain rule: d loss/dz times dz/d(log pi). And the loss is a mean over pairs."
        assert (mine < 0).all(), "HINT: raising the chosen log probability always lowers the loss."


def test_grpo_advantages_table():
    r = torch.tensor([[1, 0, 0, 1], [1, 1, 1, 1], [0, 0, 0, 0], [.5, .5, .5, .51]], dtype=torch.float64)
    want = t(.9998, -.9998, -.9998, .9998, 0, 0, 0, 0, 0, 0, 0, 0, -.564, -.564, -.564, 1.693).view(4, 4)
    assert torch.allclose(grpo_advantages(r), want, atol=6e-4), \
        "HINT: Lesson 19.5 table: groups are rows, population std, and eps is added to the std."
    assert torch.allclose(grpo_advantages(r, divide_by_std=False)[3], t(-.0025, -.0025, -.0025, .0075)), \
        "HINT: Dr. GRPO keeps the raw deviation."


def test_grpo_clip():
    mask, old = torch.ones(1, 1), torch.zeros(1, 1)
    for ratio, adv, want in ((1.5, 1, 1.2), (0.5, 1, 0.5), (0.5, -1, -0.8), (1.5, -1, -1.5)):
        got = -grpo_loss(torch.tensor([[math.log(ratio)]]), old, torch.tensor([float(adv)]), mask).item()
        assert got == pytest.approx(want), f"ratio {ratio}, advantage {adv}: {got}. HINT: the minimum is pessimistic for both signs."


def test_grpo_length_normalization():
    mask = torch.tensor([[1., 0, 0, 0], [1, 1, 1, 1]])
    zero, adv = torch.zeros(2, 4), torch.tensor([1., -1])
    assert grpo_loss(zero, zero, adv, mask).item() == pytest.approx(0), "HINT: each output is averaged over its own tokens."
    assert grpo_loss(zero, zero, adv, mask, length_normalize=False).item() == pytest.approx(1.5), \
        "HINT: without 1/|o| the long output weighs four tokens."
    grads = {}
    for norm in (True, False):
        x = zero.clone().requires_grad_()
        grpo_loss(x, zero, adv, mask, length_normalize=norm).backward()
        grads[norm] = x.grad
    assert grads[True][1, 0].item() == pytest.approx(grads[False][1, 0].item() / 4), "HINT: 1/|o| shrinks the push on long outputs."


def test_equal_rewards_give_no_policy_gradient():
    x = torch.zeros(4, 3, requires_grad=True)
    grpo_loss(x, torch.zeros(4, 3), grpo_advantages(torch.ones(1, 4))[0], torch.ones(4, 3)).backward()
    assert x.grad.abs().sum() == 0, "HINT: the zero-signal case. Only a KL term could still move the policy."


def test_mean_kl_direction_and_mask():
    p, q = t(.9, .1).log().repeat(1, 3, 1), t(.5, .5).log().repeat(1, 3, 1)
    want = .9 * math.log(1.8) + .1 * math.log(.2)
    assert mean_kl(p, q, torch.tensor([[1., 0]])).item() == pytest.approx(want, abs=1e-6), \
        "HINT: weight by the policy, average over masked positions only."
    assert mean_kl(p, p, torch.ones(1, 2)).item() == pytest.approx(0, abs=1e-7)
