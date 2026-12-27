"""From a clip request to latent shape, tokens, attention entries, FLOPs and seconds.

Lessons GM7.1, GM7.2 and GM7.4. You write the TODOs. Use plain integer arithmetic for
counts. FLOPs are floats. Text tokens, embeddings and the VAE are not counted.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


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
    asked = max(1, math.ceil(round(duration_s * fps, 9)))
    return 1 + ct * math.ceil((asked - 1) / ct)


def lost_frames(frames: int, ct: int) -> int:
    """Input frames missing from the output if T is computed with floor division."""
    return (frames - 1) % ct


def latent_shape(frames: int, height: int, width: int, c: Contract) -> tuple[int, int, int, int]:
    """(T, latent height, latent width, channels).

    Raise ValueError if the frame count does not fit the causal first-frame rule, or if a
    side is not a multiple of cs * patch. Never round silently.
    """
    if frames < 1 or (frames - 1) % c.ct:
        raise ValueError(f"{frames} frames do not fit 1 + k * {c.ct}")
    if height % (c.cs * c.patch) or width % (c.cs * c.patch):
        raise ValueError(f"{height}x{width} is not a multiple of {c.cs * c.patch}")
    return 1 + (frames - 1) // c.ct, height // c.cs, width // c.cs, c.channels


def tokens(frames: int, height: int, width: int, c: Contract) -> tuple[int, int, int]:
    """(T, S, N): latent frames, tokens per latent frame, total tokens."""
    t, h, w, _ = latent_shape(frames, height, width, c)
    s = (h // c.patch) * (w // c.patch)
    return t, s, t * s


def compression_ratio(frames: int, height: int, width: int, c: Contract) -> float:
    """RGB pixel values divided by latent values."""
    return frames * height * width * 3 / math.prod(latent_shape(frames, height, width, c))


def score_entries(t: int, s: int, pattern: str) -> int:
    """Query-key pairs per head. pattern is "full", "spatial", "temporal" or "factored".

    "factored" is one spatial layer plus one temporal layer. Any other name: ValueError.
    """
    counts = {"full": (t * s) ** 2, "spatial": t * s * s, "temporal": s * t * t}
    counts["factored"] = counts["spatial"] + counts["temporal"]
    if pattern not in counts:
        raise ValueError(pattern)
    return counts[pattern]


def call_flops(t: int, s: int, m: Denoiser, pattern: str = "full") -> tuple[float, float]:
    """(linear, attention) FLOPs of one denoiser call on one batch element.

    For "factored", each of the m.layers blocks holds one spatial and one temporal layer,
    and the linear parameters stay m.params.
    """
    return 2.0 * m.params * t * s, 4.0 * m.layers * m.width * score_entries(t, s, pattern)


def sampling_flops(t: int, s: int, m: Denoiser, steps: int, guidance: bool, pattern: str = "full") -> float:
    """Total denoising FLOPs for a clip. With classifier-free guidance both branches run."""
    return steps * (2 if guidance else 1) * sum(call_flops(t, s, m, pattern))


def crossover_tokens(m: Denoiser) -> float:
    """N at which full attention costs as much as the linear layers."""
    return m.params / (2 * m.layers * m.width)


def parallel_seconds(flops: float, rate: float, gpus: int, evaluations: int, layers: int,
                     comm_s_per_layer: float) -> float:
    """Denoising seconds with the sequence split over `gpus`.

    rate is achieved FLOP/s per GPU. Compute splits perfectly. Each layer of each
    evaluation pays comm_s_per_layer, and one GPU pays no communication.
    """
    comm = 0.0 if gpus == 1 else evaluations * layers * comm_s_per_layer
    return flops / rate / gpus + comm
