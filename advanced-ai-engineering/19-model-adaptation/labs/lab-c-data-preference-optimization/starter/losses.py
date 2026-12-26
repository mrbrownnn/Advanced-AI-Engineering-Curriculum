"""Objectives of Lessons 19.4 and 19.5. You write this file.

Alignment rule for the whole file: a batch `ids` is [N, T]. logits[:, t] predict
ids[:, t + 1]. Per-token arrays therefore have T - 1 columns, and column t belongs to the
TARGET token ids[:, t + 1]. Masks are floats, 1 where a target token counts.
Logs are natural logs. Policies are differentiable; references are plain numbers.
"""
from __future__ import annotations

import torch


def token_logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """[N, T-1]: log probability of each target token."""
    raise NotImplementedError("HINT: which logits predict the first response token?")


def response_mask(prompt_lengths, total_lengths, t_max: int) -> torch.Tensor:
    """[N, t_max-1]: 1 where the target is a response token, including its EOS; 0 on prompt and padding.

    total_lengths = prompt + response, before padding. t_max is the padded length T.
    """
    raise NotImplementedError("HINT: a response token at position i of ids is a target in column i - 1.")


def masked_mean_loss(logits, ids, mask) -> torch.Tensor:
    """Token-mean cross-entropy over the masked targets of the whole batch (a scalar)."""
    raise NotImplementedError("HINT: divide by the number of tokens that carry loss.")


def loss_share(logits, ids, response, included) -> float:
    """Share of the summed loss over `included` targets that comes from `response` targets."""
    raise NotImplementedError("HINT: Lesson 19.4: this is not the token share.")


def sequence_logprob(logits, ids, mask) -> torch.Tensor:
    """[N]: log probability of each whole response given its prompt."""
    raise NotImplementedError("HINT: a product of probabilities is a sum of logs. A mean would be another quantity.")


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float) -> torch.Tensor:
    """Mean DPO loss over pairs. Each argument is an [N] tensor of sequence log probabilities.

    It must stay finite for a margin of -1000.
    """
    raise NotImplementedError("HINT: two log ratios, their difference, then a logistic loss that does not take log(0).")


def dpo_grad_wrt_chosen(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float) -> torch.Tensor:
    """[N]: d(mean loss) / d(policy_chosen), derived on paper. Do not call autograd here."""
    raise NotImplementedError("HINT: the derivative of -log sigmoid(z) with respect to z is sigmoid(z) - 1.")


def grpo_advantages(rewards: torch.Tensor, *, eps: float = 1e-4, divide_by_std: bool = True) -> torch.Tensor:
    """[prompts, G] rewards -> advantages, normalized inside each group with the population std.

    With divide_by_std=False only the mean is removed (Dr. GRPO).
    """
    raise NotImplementedError("HINT: which axis is a group? What does torch.std compute by default?")


def grpo_loss(logp, logp_old, advantages, mask, *, clip: float = 0.2, length_normalize: bool = True) -> torch.Tensor:
    """Negative clipped objective of Lesson 19.5, without the KL term. A scalar to minimize.

    logp, logp_old  [N, T-1] token log probabilities; advantages [N]; mask [N, T-1].
    Per output: the masked mean over its tokens, or the masked sum when length_normalize is
    False. Then the mean over the N outputs.
    """
    raise NotImplementedError("HINT: take the minimum per token, after multiplying by the advantage.")


def mean_kl(logits, ref_logits, mask) -> torch.Tensor:
    """Mean over masked targets of KL(policy || reference) between next-token distributions.

    This is exact per position. The positions come from whatever `ids` you evaluated on, so
    sample them from the policy if you want KL(policy || reference) of whole outputs.
    """
    raise NotImplementedError("HINT: which distribution weights the log ratio? KL is not symmetric.")
