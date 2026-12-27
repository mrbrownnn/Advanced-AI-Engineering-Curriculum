"""From a clip request to latent shape, tokens, attention entries, FLOPs and seconds.

Lessons GM7.1, GM7.2 and GM7.4. You write the TODOs. Use plain integer arithmetic for
counts. FLOPs are floats. Text tokens, embeddings and the VAE are not counted.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    """Latent and sequence contract of one model."""
    ct: int = 4          # temporal compression
    cs: int = 8          # spatial compression per side
    channels: int = 16   # latent channels
    patch: int = 2       # denoiser patch side, in latent pixels


@dataclass(frozen=True)
class Denoiser:
    """Sizes that enter the FLOP model. The defaults are Lesson GM7.4's illustrative ones."""
    params: float = 5e9  # parameters in linear layers
    layers: int = 42     # layers that contain attention
    width: int = 3072


def valid_frames(duration_s: float, fps: float, ct: int) -> int:
    """Smallest F that covers duration * fps frames and that a causal VAE encodes exactly.

    At least 1. 5 s at 24 fps with ct = 4 is 121, not 120.
    """
    raise NotImplementedError("HINT: round the request up to whole frames, then the frames after the first up to whole groups.")


def lost_frames(frames: int, ct: int) -> int:
    """Input frames missing from the output if T is computed with floor division."""
    raise NotImplementedError("HINT: how many frames after the first do not fill a group?")


def latent_shape(frames: int, height: int, width: int, c: Contract) -> tuple[int, int, int, int]:
    """(T, latent height, latent width, channels).

    Raise ValueError if the frame count does not fit the causal first-frame rule, or if a
    side is not a multiple of cs * patch. Never round silently.
    """
    raise NotImplementedError("HINT: check first, divide second. The first frame gets a latent frame of its own.")


def tokens(frames: int, height: int, width: int, c: Contract) -> tuple[int, int, int]:
    """(T, S, N): latent frames, tokens per latent frame, total tokens."""
    raise NotImplementedError("HINT: start from latent_shape. The patch divides each side.")


def compression_ratio(frames: int, height: int, width: int, c: Contract) -> float:
    """RGB pixel values divided by latent values."""
    raise NotImplementedError("HINT: count values on both sides, channels included.")


def score_entries(t: int, s: int, pattern: str) -> int:
    """Query-key pairs per head. pattern is "full", "spatial", "temporal" or "factored".

    "factored" is one spatial layer plus one temporal layer. Any other name: ValueError.
    """
    raise NotImplementedError("HINT: (number of independent attention problems) x queries x keys.")


def call_flops(t: int, s: int, m: Denoiser, pattern: str = "full") -> tuple[float, float]:
    """(linear, attention) FLOPs of one denoiser call on one batch element.

    For "factored", each of the m.layers blocks holds one spatial and one temporal layer,
    and the linear parameters stay m.params.
    """
    raise NotImplementedError("HINT: Lesson GM7.4: one term per token, one term per score entry.")


def sampling_flops(t: int, s: int, m: Denoiser, steps: int, guidance: bool, pattern: str = "full") -> float:
    """Total denoising FLOPs for a clip. With classifier-free guidance both branches run."""
    raise NotImplementedError("HINT: evaluations = steps x branches.")


def crossover_tokens(m: Denoiser) -> float:
    """N at which full attention costs as much as the linear layers."""
    raise NotImplementedError("HINT: set the two terms of the full-attention call equal.")


def parallel_seconds(flops: float, rate: float, gpus: int, evaluations: int, layers: int,
                     comm_s_per_layer: float) -> float:
    """Denoising seconds with the sequence split over `gpus`.

    rate is achieved FLOP/s per GPU. Compute splits perfectly. Each layer of each
    evaluation pays comm_s_per_layer, and one GPU pays no communication.
    """
    raise NotImplementedError("HINT: which term shrinks with the GPU count, and which does not?")
