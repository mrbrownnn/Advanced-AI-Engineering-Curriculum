"""PROVIDED. Synthetic turns, two simple VADs, and a toy decoder with state. Read it; do not edit.

A "voice" is a sum of harmonics with a slow envelope, over white noise. It is not speech.
Assumption that decides the cutoff curve: pauses inside a turn are log-normal with median
0.25 s and sigma 0.7, so about 16% are longer than 0.5 s.
"""
from __future__ import annotations

import numpy as np

RATE = 8000


def conversation(seed, turns=60, gap_s=(3.0, 4.0), echo_db=None, echo_s=2.5):
    """(samples, [(start, end)]). A turn is 2 to 5 voiced stretches with pauses. With `echo_db`
    the system's own reply starts 0.25 s after each turn and leaks into the microphone."""
    rng = np.random.default_rng(seed)
    pieces, truth, t = [np.zeros(RATE)], [], 1.0

    echo_rng = np.random.default_rng(seed + 500)      # its own generator: same turns with and without echo

    def voice(rng, seconds, gain=0.1):
        n = int(seconds * RATE)
        x = np.arange(n) / RATE
        f0 = rng.uniform(100, 220)
        wave = sum(np.sin(2 * np.pi * f0 * h * x + rng.uniform(0, 6)) / h for h in range(1, 8))
        edge = np.minimum(1, np.minimum(x, x[::-1]) / 0.03)
        return gain * wave * edge * (0.75 + 0.25 * np.sin(2 * np.pi * 4 * x))

    for _ in range(turns):
        start = t
        for part in range(rng.integers(2, 6)):
            if part:
                pieces.append(np.zeros(int(rng.lognormal(np.log(0.25), 0.7) * RATE)))
            pieces.append(voice(rng, rng.uniform(0.4, 1.4)))
        t = sum(map(len, pieces)) / RATE
        truth.append((start, t))
        gap = np.zeros(int(rng.uniform(*gap_s) * RATE))
        if echo_db is not None:
            reply, at = voice(echo_rng, echo_s, 0.1 * 10 ** (echo_db / 20)), RATE // 4
            gap[at:at + len(reply)] += reply
        pieces.append(gap)
        t += len(gap) / RATE
    x = np.concatenate(pieces)
    return x + rng.normal(0, 0.004, len(x)), truth


def vad_flags(samples, kind):
    """(speech flag per frame, frame seconds). "energy": 30 ms frames, one threshold.
    "smoothed": 32 ms frames, mean level of the last 4 frames, a stand-in for a VAD with memory."""
    frame_s = 0.030 if kind == "energy" else 0.032
    n = int(round(frame_s * RATE))
    frames = samples[:len(samples) // n * n].reshape(-1, n)
    level = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
    if kind == "smoothed":
        padded = np.concatenate([np.full(3, level[0]), level])
        level = np.convolve(padded, np.ones(4) / 4, "valid")
    return level > -35.0, frame_s


def onset_errors(seed, carry, turns=300, length=40, onset=8):
    """Symbol error rate at turn onsets and later, for a nearest-code decoder that subtracts a
    running mean (its state). Each conversation has a constant channel offset. `carry` keeps the
    state across turns; otherwise every turn starts from zero."""
    rng = np.random.default_rng(seed)
    code = np.linalg.qr(rng.standard_normal((12, 12)))[0]
    code, wrong = np.concatenate([code, -code]), np.zeros((turns, length))
    offset, mean, count = rng.normal(0, 0.5, 12), np.zeros(12), 0
    for turn in range(turns):
        if not carry:
            mean, count = np.zeros(12), 0
        for i, s in enumerate(rng.integers(0, 24, length)):
            x = code[s] + offset + rng.normal(0, 0.2, 12)
            count = min(count + 1, 200)
            mean = mean + (x - mean) / count if count > 1 or carry else x / 5
            wrong[turn, i] = np.argmax(code @ (x - mean)) != s
    return wrong[:, :onset].mean(), wrong[:, onset:].mean()
