"""A streaming decoder: token frames in, samples out, any number of frames per call.

    dec = StreamDecoder()
    audio = [dec.step(chunk) for chunk in chunks] + [dec.finish()]
    dec.reset()                      # before the next utterance

Structure: a causal filter over 5 frames, then a skip path plus a branch that looks one frame
ahead, then overlap-add synthesis. The weights are random but fixed: this is a test object
for streaming, not a codec that sounds like anything.
"""
import numpy as np

DIM, HOP = 8, 40
CAUSAL, CENTRED = 5, 3      # filter lengths in frames


def _filter(x, weights):
    """[T + k - 1, DIM] -> [T, DIM]: every output frame uses k consecutive input frames."""
    k = len(weights)
    return sum(x[i:len(x) - k + 1 + i] @ weights[i] for i in range(k))


class StreamDecoder:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.causal = rng.normal(size=(CAUSAL, DIM, DIM)) / np.sqrt(CAUSAL * DIM)
        self.centred = rng.normal(size=(CENTRED, DIM, DIM)) / np.sqrt(CENTRED * DIM)
        self.synthesis = rng.normal(size=(DIM, 2 * HOP)) * np.hanning(2 * HOP) / np.sqrt(DIM)
        self.reset()

    def reset(self, what="all"):
        """what: "all" state, or "filters" for the two filter histories and the overlap only."""
        self.history = np.zeros((CAUSAL - 1, DIM))
        self.ahead = np.zeros((1, DIM))
        self.overlap = np.zeros(HOP)
        if what == "all":
            self.waiting = np.zeros((0, DIM))

    def _last_frames(self, x, n):
        """The final n frames of x, with silence in front when x is shorter."""
        kept = x[-n:]
        return np.concatenate([np.zeros((n - len(kept), DIM)), kept])

    def _causal_filter(self, x):
        """Filter this call's frames after the frames kept from earlier calls."""
        joined = np.concatenate([self.history, x])
        self.history = self._last_frames(x, CAUSAL - 1)
        return np.tanh(_filter(joined, self.causal))

    def _add_branch(self, skip, branch_input):
        """The branch runs one frame late, so skip frames wait for their partner."""
        joined = np.concatenate([self.ahead, branch_input])
        self.ahead = joined[-(CENTRED - 1):]
        ready = _filter(joined, self.centred) if len(joined) >= CENTRED else np.zeros((0, DIM))
        self.waiting = np.concatenate([self.waiting, skip])
        out = self.waiting[:len(ready)] + ready
        self.waiting = self.waiting[len(ready):]
        return out

    def _synthesise(self, frames):
        out = []
        for grain in frames @ self.synthesis:
            out.append(self.overlap + grain[:HOP])
            self.overlap = grain[HOP:]
        return np.concatenate(out) if out else np.zeros(0)

    def step(self, frames):
        """frames [T, DIM], T >= 1. Returns the samples that are final after this call."""
        h = self._causal_filter(np.asarray(frames, float))
        return self._synthesise(self._add_branch(h, h))

    def finish(self):
        """End of the utterance: release the frame that still waits for its look-ahead."""
        return self._synthesise(self._add_branch(np.zeros((0, DIM)), np.zeros((1, DIM))))
