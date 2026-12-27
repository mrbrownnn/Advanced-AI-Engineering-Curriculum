"""Three toy codecs with the same bits per frame: acoustic RVQ, distilled RVQ, split RVQ.

The latent of a frame is its centred log-mel vector. The "teacher" is a stand-in for
self-supervised features: log-mel minus its mean over the utterance, smoothed over 50 ms,
reduced to 12 principal components. It uses NO phone labels. Removing the utterance mean
removes much of the speaker, so "the teacher is speaker-poor" is an assumption built in here.

The codec never sees the teacher when it encodes. It has a linear student, fitted to
predict the teacher from five neighbouring latents.
"""
import torch

from fit import fit_rvq, kmeans
from quantizers import nearest, rvq_decode, rvq_encode


def _context(z, reach=2):
    """[T, d] -> [T, d * (2 * reach + 1) + 1] with edge frames repeated and a constant."""
    t = torch.arange(len(z))
    near = [z[(t + k).clamp(0, len(z) - 1)] for k in range(-reach, reach + 1)]
    return torch.cat([*near, torch.ones(len(z), 1)], 1)


def _ridge(a, b, strength=1.0):
    return torch.linalg.solve(a.T @ a + strength * torch.eye(a.shape[1]), a.T @ b)


class ToySemanticCodec:
    """kind: "acoustic", "distilled" (one residual stack) or "split" (level 1 in parallel)."""

    def __init__(self, kind, mels, size=64, levels=4, seed=0):
        self.kind, self.size, self.levels = kind, size, levels
        z = [torch.as_tensor(m, dtype=torch.float32) for m in mels]
        self.centre = torch.cat(z).mean(0)
        z = [m - self.centre for m in z]
        flat = torch.cat(z)
        self.semantic = None
        if kind != "acoustic":
            smooth = [_context(m - m.mean(0))[:, :-1].reshape(len(m), 5, -1).mean(1) for m in z]
            teacher = torch.cat(smooth)
            teacher = teacher @ torch.linalg.svd(teacher, full_matrices=False)[2][:12].T
            context = torch.cat([_context(m) for m in z])
            self.student = _ridge(context, teacher)
            features = context @ self.student
            self.semantic = kmeans(features, size, seed=seed)
            idx = nearest(features, self.semantic)
            count = torch.bincount(idx, minlength=size).clamp(min=1)[:, None]
            self.embed = torch.zeros(size, flat.shape[1]).index_add_(0, idx, flat) / count
            rest = flat - self.embed[idx] if kind == "distilled" else flat
            self.books = fit_rvq(rest, size, levels - 1, seed)
        else:
            self.books = fit_rvq(flat, size, levels, seed)
        # One decoder per level count: the sum of one learned vector per chosen code.
        codes = torch.cat([self._codes(m) for m in z])
        self.decoders = [_ridge(self._one_hot(codes[:, :q]), flat) for q in range(1, levels + 1)]

    def _codes(self, z):
        if self.semantic is None:
            return rvq_encode(z, self.books)
        first = nearest(_context(z) @ self.student, self.semantic)
        rest = z - self.embed[first] if self.kind == "distilled" else z
        return torch.cat([first[:, None], rvq_encode(rest, self.books)], 1)

    def _one_hot(self, codes):
        return torch.nn.functional.one_hot(codes, self.size).float().flatten(1)

    def encode(self, mel):
        """[T, 40] dB -> codes [T, levels] as a numpy array."""
        return self._codes(torch.as_tensor(mel, dtype=torch.float32) - self.centre).numpy()

    def decode(self, codes, levels):
        """Codes [T, >= levels] -> mel [T, 40] in dB from the first `levels` levels."""
        return (self._one_hot(torch.as_tensor(codes)[:, :levels]) @ self.decoders[levels - 1] + self.centre).numpy()
