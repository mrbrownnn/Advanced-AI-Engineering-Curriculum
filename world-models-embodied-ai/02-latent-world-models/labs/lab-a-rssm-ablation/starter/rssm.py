"""A small recurrent state-space model with ablation switches (Lesson WM2.2).

The networks are provided. You write the methods that raise NotImplementedError.
Shapes: h is [B, hidden]; z is [B, variables * classes], flat; probabilities are
[..., variables, classes]. actions[:, t] is the action that led INTO frame t.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from world import ACTION_DIM, OBS_DIM


@dataclass(frozen=True)
class Config:
    deterministic: bool = True    # False: h_t forgets h_{t-1}
    stochastic: bool = True       # False: z_t is the probability vector, never a sample
    free_nats: float = 1.0        # 0 turns free bits off
    beta_dyn: float = 1.0
    beta_rep: float = 0.1
    unimix: float = 0.01
    hidden: int = 48
    variables: int = 4
    classes: int = 8

    @property
    def z_dim(self) -> int:
        return self.variables * self.classes


class RSSM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, z = cfg.hidden, cfg.z_dim
        self.cell = nn.GRUCell(z + ACTION_DIM, d)
        with torch.no_grad():                          # start with a GRU that mostly keeps h
            self.cell.bias_ih[d:2 * d] += 1.0
        self.prior_net = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, z))
        self.post_net = nn.Sequential(nn.Linear(d + OBS_DIM, d), nn.SiLU(), nn.Linear(d, z))
        self.decoder = nn.Sequential(nn.Linear(d + z, d), nn.SiLU(), nn.Linear(d, OBS_DIM))
        self.reward = nn.Sequential(nn.Linear(d + z, d), nn.SiLU(), nn.Linear(d, 1))

    # ---- you write these -------------------------------------------------------------

    def probs(self, logits: torch.Tensor) -> torch.Tensor:
        """[..., variables * classes] logits to [..., variables, classes] probabilities,
        mixed with cfg.unimix of the uniform distribution over classes."""
        raise NotImplementedError("HINT: the smallest possible probability is unimix / classes.")

    def sample(self, probs: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """One draw per variable, returned flat: [..., variables * classes].

        stochastic=True: a one-hot sample in the forward pass, while the gradient flows
        into probs as if the output were probs (straight-through).
        stochastic=False: return probs itself, flat. Use only `gen` for randomness.
        """
        raise NotImplementedError("HINT: hard value forward, soft gradient backward. Which part do you detach?")

    def recurrent(self, h, z, action) -> torch.Tensor:
        """h_t from (h_{t-1}, z_{t-1}, a_{t-1}). Cell input is z then action.
        deterministic=False: the result may not depend on h_{t-1}."""
        raise NotImplementedError("HINT: for the ablation, give the cell an h that carries nothing.")

    def observe(self, obs, actions, gen) -> dict:
        """Filter a sequence: start from initial(), then at every t update h, form the
        posterior from the frame, and sample z from it.

        Returns {"h": [B, T, hidden], "z": [B, T, z_dim], "post" and "prior": [B, T, variables, classes]}.
        """
        raise NotImplementedError("HINT: h_t may not see frame t. Which z enters the next step?")

    def imagine(self, h, z, actions, gen) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll forward from the state BEFORE actions[:, 0]. Return (h [B, H, hidden], z [B, H, z_dim])."""
        raise NotImplementedError("HINT: there is no frame here, so which distribution gives z?")

    # ---- provided --------------------------------------------------------------------

    def prior(self, h):
        return self.probs(self.prior_net(h))

    def posterior(self, h, obs):
        return self.probs(self.post_net(torch.cat([h, obs], -1)))

    def initial(self, n):
        return torch.zeros(n, self.cfg.hidden), torch.zeros(n, self.cfg.z_dim)

    def decode(self, h, z):
        return self.decoder(torch.cat([h, z], -1))

    def predict_reward(self, h, z, actions):
        """Reward is 0 unless the action asks, so the head only has to supply the remembered cue."""
        return actions[..., 2] * self.reward(torch.cat([h, z], -1)).squeeze(-1)
