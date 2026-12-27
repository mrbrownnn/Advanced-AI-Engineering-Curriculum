"""Provided. A toy acoustic model in teacher-forcing mode, and the clips of this lab.

It predicts the log-mel frame from the true sound labels, the true f0 and speaker numbers. It is
trained by regression, so it returns something like an average frame: too smooth, as real predicted
mels often are. Because labels and f0 come from the recording, frame i of the prediction belongs to
frame i of the audio.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from melspec import log_mel
from toyvoc import frame_centres, frame_targets
from voices import SOUNDS, Speaker, utterance


@dataclass
class Clip:
    speaker: str
    text: int                    # index of the sound sequence
    audio: np.ndarray
    inputs: np.ndarray           # [frames, features] for the acoustic model
    mel: np.ndarray              # ground-truth log-mel [frames, n_mels] under the vocoder's contract
    mag: np.ndarray              # target log magnitude [frames, bins]
    f0: np.ndarray               # [frames], Hz, 0 = unvoiced


def texts(n: int, seed: int = 0) -> list[list[str]]:
    rng = np.random.default_rng((seed, 21))
    return [[SOUNDS[i] for i in rng.choice(7, 12, p=[.17, .17, .17, .17, .16, .1, .06])] for _ in range(n)]


def make_clip(spk: Speaker, text_id: int, text: list[str], contract, seed: int, seconds: float = 1.2) -> Clip:
    audio, f0, sound = utterance(spk, seed, "read", seconds, contract.sample_rate, text)
    mag, f0_frames = frame_targets(audio, f0, contract)
    at = np.minimum(frame_centres(len(mag), contract), len(audio) - 1)
    near = [np.eye(len(SOUNDS))[sound[np.clip(at + d * contract.hop, 0, len(audio) - 1)]] for d in (-2, 0, 2)]
    person = np.tile([np.log(spk.f0 / 150), 5 * (spk.formant_scale - 1), 50 * spk.breath], (len(mag), 1))
    pitch = np.where(f0_frames > 0, np.log(np.maximum(f0_frames, 1) / 150), 0)[:, None]
    return Clip(spk.name, text_id, audio, np.hstack([*near, person, pitch]), log_mel(audio, contract).T, mag, f0_frames)


class AcousticModel:
    """Fit on clips; `mels[i]` is the target of clip i, made with any extractor."""

    def __init__(self, clips, mels, steps: int = 400, seed: int = 0):
        torch.manual_seed(seed)
        x = torch.tensor(np.concatenate([c.inputs for c in clips]), dtype=torch.float32)
        y = torch.tensor(np.concatenate(mels), dtype=torch.float32)
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 96), torch.nn.GELU(), torch.nn.Linear(96, y.shape[1]))
        self.mean, self.std = y.mean(), y.std()
        opt = torch.optim.Adam(self.net.parameters(), 3e-3)
        for _ in range(steps):
            i = torch.randint(len(x), (256,))
            opt.zero_grad()
            ((self.net(x[i]) - (y[i] - self.mean) / self.std) ** 2).mean().backward()
            opt.step()

    def teacher_forced(self, clip: Clip) -> np.ndarray:
        """Predicted log-mel [frames, n_mels], aligned with the clip."""
        with torch.no_grad():
            return (self.net(torch.tensor(clip.inputs, dtype=torch.float32)) * self.std + self.mean).double().numpy()
