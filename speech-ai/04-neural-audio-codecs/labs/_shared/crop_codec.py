"""A small codec that trains on random crops, to test what the crop length does.

It codes log-mel frames, not waveforms. One token frame covers 100 / rate mel frames. All
frame rates get the same number of FSQ dimensions per second, so the nominal bitrate is
the same. The decoder is a temporal convolution over token frames, zero-padded at the ends
of whatever it is given. The encoder looks at one token frame at a time.
"""
import torch
from torch import nn

from quantizers import fsq

torch.set_num_threads(1)
MEL_RATE = 100
DIMS_PER_SECOND = 200


class CropCodec(nn.Module):
    def __init__(self, rate, kernel=7, hidden=64, n_mels=40, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.pool = round(MEL_RATE / rate)
        self.dims = round(DIMS_PER_SECOND / rate)
        self.encoder = nn.Linear(n_mels * self.pool, self.dims)
        self.context = nn.Conv1d(self.dims, hidden, kernel, padding=kernel // 2)
        self.out = nn.Linear(hidden, n_mels * self.pool)

    def forward(self, mel):
        """mel [B, T, n_mels] with T a multiple of pool -> reconstruction of the same shape."""
        b, t, m = mel.shape
        z = self.encoder(mel.reshape(b, t // self.pool, m * self.pool))
        q = fsq(z.reshape(-1, self.dims), [5] * self.dims).reshape(z.shape)
        h = torch.nn.functional.gelu(self.context(q.transpose(1, 2))).transpose(1, 2)
        return self.out(h).reshape(b, t, m)


def train_on_crops(mels, rate, crop_frames, kernel=7, steps=300, seconds_per_batch=24.0, seed=0):
    """mels [utterances, T, n_mels], normalised. Every setting sees the same audio per step."""
    codec = CropCodec(rate, kernel, seed=seed)
    rng = torch.Generator().manual_seed(seed)
    length = crop_frames * codec.pool
    batch = max(1, round(seconds_per_batch * MEL_RATE / length))
    opt = torch.optim.Adam(codec.parameters(), lr=3e-3)
    for _ in range(steps):
        who = torch.randint(len(mels), (batch,), generator=rng)
        start = torch.randint(mels.shape[1] - length + 1, (batch,), generator=rng)
        crop = mels[who[:, None], start[:, None] + torch.arange(length)]
        loss = ((codec(crop) - crop) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return codec
