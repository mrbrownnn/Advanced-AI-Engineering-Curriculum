"""A toy autoencoder over log-mel frames that trains with your Lab B quantizers.

It has no waveform decoder and no adversarial loss. It exists to show what each quantizer
recipe does to usage, gradients and reconstruction. Train time: about a second per recipe.
"""
from dataclasses import dataclass, replace  # noqa: F401  (replace is used by experiments)

import torch
from torch import nn

from quantizers import digits_to_index, ema_step, fsq, fsq_digits, rvq_encode, rvq_train_forward

torch.set_num_threads(1)


@dataclass(frozen=True)
class Recipe:
    kind: str = "rvq"              # "rvq" or "fsq"
    update: str = "ema"            # "ema" or "gradient"
    size: int = 64                 # entries per level
    levels: int = 4
    lookup: int = 4                # dimension of the space where codes are compared
    dead_below: float = 0.5        # EMA count below which an entry is moved; 0 = never
    detach: bool = True
    far_level: int | None = None   # start this level's codebook far from the data
    fsq_levels: tuple = (8, 6, 5)
    commit: float = 0.25
    decay: float = 0.95
    latent: int = 32
    steps: int = 300
    batch: int = 256
    seed: int = 0


class ToyCodec(nn.Module):
    def __init__(self, r: Recipe, n_features: int):
        super().__init__()
        torch.manual_seed(r.seed)
        self.r = r
        d = len(r.fsq_levels) if r.kind == "fsq" else r.lookup
        self.encoder = nn.Sequential(nn.Linear(n_features, 96), nn.GELU(), nn.Linear(96, r.latent))
        self.down = nn.Identity() if d == r.latent else nn.Linear(r.latent, d)
        self.up = nn.Identity() if d == r.latent else nn.Linear(d, r.latent)
        self.decoder = nn.Sequential(nn.Linear(r.latent, 96), nn.GELU(), nn.Linear(96, n_features))
        self.rng = torch.Generator().manual_seed(r.seed)
        self.books, self.states = [], []

    def latents(self, x):
        return self.down(self.encoder(x))

    def init_books(self, x):
        """Start each level from residuals of real latents (a cheap stand-in for k-means)."""
        with torch.no_grad():
            residual = self.latents(x)
            for q in range(self.r.levels):
                book = residual[torch.randperm(len(residual), generator=self.rng)[:self.r.size]].clone()
                if q == self.r.far_level:
                    book = book + 20 * residual.std()
                    book[0] = residual.mean(0)
                self.books.append(nn.Parameter(book) if self.r.update == "gradient" else book)
                self.states.append({"count": torch.ones(self.r.size), "total": book.clone(), "book": book})
                residual = residual - book[rvq_encode(residual, [book])[:, 0]]

    def codes(self, x):
        """Codes [N, Q]; one column for FSQ."""
        with torch.no_grad():
            z = self.latents(x)
            if self.r.kind == "fsq":
                return digits_to_index(fsq_digits(z, list(self.r.fsq_levels)), list(self.r.fsq_levels))[:, None]
            return rvq_encode(z, [b.detach() for b in self.books])

    def decode(self, z_hat):
        return self.decoder(self.up(z_hat))


def commit_gradients(codec, x):
    """Norm of the encoder gradient that each level's commitment loss produces alone."""
    norms = []
    params = list(codec.encoder.parameters())
    for q in range(codec.r.levels):
        commit = rvq_train_forward(codec.latents(x), codec.books, codec.r.detach)[2]
        grads = torch.autograd.grad(commit[q], params, allow_unused=True) if commit[q].requires_grad else ()
        norms.append(sum(float((g ** 2).sum()) for g in grads if g is not None) ** 0.5)
    return norms


def train(recipe: Recipe, x: torch.Tensor, level_sampler=None):
    """x: [N, features], normalised. Returns (codec, history of replaced entries per step).

    level_sampler(batch) -> [batch] level counts. Lab C passes one for quantizer dropout. The
    decoder then sees the first n entries of each example through a single straight-through step.
    """
    codec = ToyCodec(recipe, x.shape[1])
    if recipe.kind == "rvq":
        codec.init_books(x[torch.randperm(len(x), generator=codec.rng)[:1024]])
    params = list(codec.parameters()) + (codec.books if recipe.update == "gradient" else [])
    opt = torch.optim.Adam(params, lr=2e-3)
    replaced = []
    for _ in range(recipe.steps):
        batch = x[torch.randint(len(x), (recipe.batch,), generator=codec.rng)]
        z = codec.latents(batch)
        if recipe.kind == "fsq":
            loss = ((codec.decode(fsq(z, list(recipe.fsq_levels))) - batch) ** 2).mean()
        else:
            z_hat, codes, commit, codebook = rvq_train_forward(z, codec.books, recipe.detach)
            if level_sampler is not None:
                keep = torch.as_tensor(level_sampler(len(batch)))
                partial = sum(b.detach()[codes[:, q]] * (q < keep)[:, None] for q, b in enumerate(codec.books))
                z_hat = z + (partial - z).detach()
            loss = ((codec.decode(z_hat) - batch) ** 2).mean() + recipe.commit * sum(commit)
            if recipe.update == "gradient":
                loss = loss + sum(codebook)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if recipe.kind == "rvq" and recipe.update == "ema":
            residual, n = z.detach(), 0
            for q, state in enumerate(codec.states):
                chosen = state["book"][codes[:, q]].clone()
                n += ema_step(state, residual, codes[:, q], recipe.decay, recipe.dead_below, codec.rng)
                residual = residual - chosen
            replaced.append(n)
    return codec, replaced
