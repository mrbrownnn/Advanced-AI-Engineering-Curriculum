"""Two untrained encoders that turn an image into the same number of tokens. Provided; not part of any exercise.

Weights are random: only the cost matters here. Both end with N = (side / 16)^2 tokens of width 192.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

DIM, HEADS, DEPTH, PATCH = 192, 3, 3, 16
BACKENDS = {"math": SDPBackend.MATH, "fused": SDPBackend.FLASH_ATTENTION}
torch.set_num_threads(1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv, self.out = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.up, self.down = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)

    def forward(self, z):
        b, n, d = z.shape
        q, k, v = self.qkv(self.ln1(z)).view(b, n, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        z = z + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return z + self.down(F.gelu(self.up(self.ln2(z))))


class PlainViT(nn.Module):
    """One patch convolution, then DEPTH blocks at full token count."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, DIM, PATCH, PATCH)
        self.blocks = nn.Sequential(*[Block() for _ in range(DEPTH)])

    def forward(self, x):
        return self.blocks(self.patch(x).flatten(2).transpose(1, 2))


class ConvStage(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.up, self.down = nn.Conv2d(width, 2 * width, 1), nn.Conv2d(2 * width, width, 1)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(self.depthwise(x))))


class Hierarchical(nn.Module):
    """Convolutions at strides 4, 8 and 16, then one block. In the spirit of hybrid encoders; not FastViT."""

    def __init__(self):
        super().__init__()
        w = (24, 48, DIM)
        self.stages = nn.Sequential(nn.Conv2d(3, w[0], 4, 4), ConvStage(w[0]), nn.Conv2d(w[0], w[1], 2, 2),
                                    ConvStage(w[1]), nn.Conv2d(w[1], w[2], 2, 2), ConvStage(w[2]))
        self.block = Block()

    def forward(self, x):
        return self.block(self.stages(x).flatten(2).transpose(1, 2))


def build(name, dtype=torch.float32):
    torch.manual_seed(0)
    return {"plain": PlainViT, "hierarchical": Hierarchical}[name]().to(dtype).eval().requires_grad_(False)


def image(tokens_per_side, batch=1, dtype=torch.float32):
    side = PATCH * tokens_per_side
    return torch.randn(batch, 3, side, side, dtype=dtype, generator=torch.Generator().manual_seed(1))


def backend(name):
    """Context manager that allows exactly one attention kernel."""
    return sdpa_kernel(BACKENDS[name])
