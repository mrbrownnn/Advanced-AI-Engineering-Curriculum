"""Objectives of Lessons 19.4 and 19.5. Reference.

Alignment rule for the whole file: a batch `ids` is [N, T]. logits[:, t] predict
ids[:, t + 1]. Per-token arrays therefore have T - 1 columns, and column t belongs to the
TARGET token ids[:, t + 1]. Masks are floats, 1 where a target token counts.
Logs are natural logs. Policies are differentiable; references are plain numbers.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def token_logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """[N, T-1]: log probability of each target token."""
    return F.log_softmax(logits[:, :-1].float(), -1).gather(-1, ids[:, 1:, None])[..., 0]


def response_mask(prompt_lengths, total_lengths, t_max: int) -> torch.Tensor:
    """[N, t_max-1]: 1 where the target is a response token, including its EOS; 0 on prompt and padding.

    total_lengths = prompt + response, before padding. t_max is the padded length T.
    """
    target = torch.arange(1, t_max)[None]
    start, end = torch.as_tensor(prompt_lengths)[:, None], torch.as_tensor(total_lengths)[:, None]
    return ((target >= start) & (target < end)).float()


def masked_mean_loss(logits, ids, mask) -> torch.Tensor:
    """Token-mean cross-entropy over the masked targets of the whole batch (a scalar)."""
    return -(token_logprobs(logits, ids) * mask).sum() / mask.sum()


def loss_share(logits, ids, response, included) -> float:
    """Share of the summed loss over `included` targets that comes from `response` targets."""
    loss = -token_logprobs(logits, ids)
    return float((loss * response).sum().detach() / (loss * included).sum().detach())


def sequence_logprob(logits, ids, mask) -> torch.Tensor:
    """[N]: log probability of each whole response given its prompt."""
    return (token_logprobs(logits, ids) * mask).sum(1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float) -> torch.Tensor:
    """Mean DPO loss over pairs. Each argument is an [N] tensor of sequence log probabilities.

    It must stay finite for a margin of -1000.
    """
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    return -F.logsigmoid(margin).mean()


def dpo_grad_wrt_chosen(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float) -> torch.Tensor:
    """[N]: d(mean loss) / d(policy_chosen), derived on paper. Do not call autograd here."""
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    return -beta * torch.sigmoid(-margin) / len(margin)


def grpo_advantages(rewards: torch.Tensor, *, eps: float = 1e-4, divide_by_std: bool = True) -> torch.Tensor:
    """[prompts, G] rewards -> advantages, normalized inside each group with the population std.

    With divide_by_std=False only the mean is removed (Dr. GRPO).
    """
    centered = rewards - rewards.mean(1, keepdim=True)
    return centered / (rewards.std(1, keepdim=True, unbiased=False) + eps) if divide_by_std else centered


def grpo_loss(logp, logp_old, advantages, mask, *, clip: float = 0.2, length_normalize: bool = True) -> torch.Tensor:
    """Negative clipped objective of Lesson 19.5, without the KL term. A scalar to minimize.

    logp, logp_old  [N, T-1] token log probabilities; advantages [N]; mask [N, T-1].
    Per output: the masked mean over its tokens, or the masked sum when length_normalize is
    False. Then the mean over the N outputs.
    """
    ratio, adv = (logp - logp_old).exp(), advantages[:, None]
    term = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv) * mask
    per_output = term.sum(1) / mask.sum(1) if length_normalize else term.sum(1)
    return -per_output.mean()


def mean_kl(logits, ref_logits, mask) -> torch.Tensor:
    """Mean over masked targets of KL(policy || reference) between next-token distributions.

    This is exact per position. The positions come from whatever `ids` you evaluated on, so
    sample them from the policy if you want KL(policy || reference) of whole outputs.
    """
    p, q = F.log_softmax(logits[:, :-1].float(), -1), F.log_softmax(ref_logits[:, :-1].float(), -1)
    return ((p.exp() * (p - q)).sum(-1) * mask).sum() / mask.sum()
