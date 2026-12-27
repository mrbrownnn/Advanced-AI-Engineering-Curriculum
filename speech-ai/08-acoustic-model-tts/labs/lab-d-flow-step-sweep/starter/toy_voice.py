"""PROVIDED: a synthetic "voice" whose ideal flow-matching velocity is known in closed form.

One token of speech is a point in 12 dimensions: 6 for content and 6 for the speaker. Given a text
token and a speaker, the token can be spoken in one of two ways (two modes that differ in both
parts). Speakers are random parameter vectors, not people. There is no network and no audio.

The data is a mixture of Gaussians, so E[x1 - x0 | x_t] has an exact formula. The conditional
field knows the text and the speaker. The unconditional field knows neither. A trained network
would add its own errors to both.
"""
from __future__ import annotations

import numpy as np

CONTENT, SPEAKER, STD = 6, 6, 0.15


class Voice:
    def __init__(self, contents: int = 16, speakers: int = 6, seed: int = 0, mode_gap: float = 0.5):
        rng = np.random.default_rng(seed)
        self.content = rng.normal(0, 1.0, (contents, CONTENT))
        self.speaker = 0.8 + rng.normal(0, 0.6, (speakers, SPEAKER))      # voices share a common part
        shift = rng.normal(size=(contents, CONTENT + SPEAKER))
        self.shift = mode_gap * shift / np.linalg.norm(shift, axis=1, keepdims=True) * np.sqrt(3)
        c, s = np.meshgrid(np.arange(contents), np.arange(speakers), indexing="ij")
        self.everything = self.modes(c.ravel(), s.ravel()).reshape(-1, CONTENT + SPEAKER)

    def modes(self, c, s) -> np.ndarray:
        """(N, 2, 12) centres of the two ways to say content c[i] in voice s[i]."""
        centre = np.concatenate([self.content[c], self.speaker[s]], axis=1)
        return np.stack([centre - self.shift[c], centre + self.shift[c]], axis=1)

    def field(self, c, s):
        """A function velocity(x, t, conditional) for tokens with contents c and speakers s."""
        own = self.modes(np.asarray(c), np.asarray(s))

        def velocity(x, t: float, conditional: bool = True) -> np.ndarray:
            centres = own if conditional else self.everything[None]
            var = (1 - t) ** 2 + (t * STD) ** 2
            sq = ((x[:, None, :] - t * centres) ** 2).sum(-1)
            w = np.exp(-0.5 * (sq - sq.min(1, keepdims=True)) / var)
            w /= w.sum(1, keepdims=True)
            mean = (w[:, None, :] @ np.broadcast_to(centres, (len(x), *centres.shape[1:])))[:, 0]
            return mean + (t * STD ** 2 - (1 - t)) / var * (x - t * mean)
        return velocity

    # Scores per token. x: (N, 12) generated tokens.
    def content_error(self, x, c) -> np.ndarray:
        """1 where the nearest content centre is another content. Stands in for word errors."""
        d = ((x[:, None, :CONTENT] - self.content[None]) ** 2).sum(-1)
        return (d.argmin(1) != c).astype(float)

    def similarity(self, x, s) -> np.ndarray:
        """Cosine between the token's speaker part and the target voice, common part removed."""
        a = x[:, CONTENT:] - self.speaker.mean(0)
        b = self.speaker[s] - self.speaker.mean(0)
        return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)

    def off_mode(self, x, c, s) -> np.ndarray:
        """Distance to the nearest true mode, in units of the spread of real tokens (about 1 is ideal)."""
        d = ((x[:, None, :] - self.modes(np.asarray(c), np.asarray(s))) ** 2).sum(-1).min(1)
        return np.sqrt(d / (CONTENT + SPEAKER)) / STD


# Only the 7-step row is given in the module README. Copy other rows from the pinned
# get_epss_timesteps before you use them. Values are multiples of 1/32.
EPSS_TABLE = {7: (0, 2, 4, 6, 8, 16, 24, 32)}
