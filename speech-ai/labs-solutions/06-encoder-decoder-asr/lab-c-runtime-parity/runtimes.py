"""Provided. Three runtimes as settings around ONE simulated decoder (Lab B's toy).

What is taken from Lesson 6.6 (CLM-017, CLM-022): the reference thresholds 2.4 / -1.0 / 0.6
and its temperature tuple; greedy decoding as the Python default; guards that default to
None and a ratio on token-id bytes in transformers; VAD on and timestamps off as the batched
faster-whisper defaults, and VAD off and timestamps on in the sequential call.

What is assumed here and must be checked at the pinned commit before you rely on it: every
other default in RUNTIMES, the VAD onset, how batched chunks are cut, and the costs.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from bugged_transcribe import Options, text_ratio, transcribe
from guards import Signals, Thresholds, avg_logprob, needs_fallback, should_skip, silence_guard
from ratios import token_byte_ratio
from seek import cut_window
from toy_longform import EOT, Recording, apply_vad, decode, to_text

VOCAB_SIZE = 51_865
TUPLE = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass(frozen=True)
class Config:
    name: str
    ratio_unit: str                       # "text" or "token_bytes"
    batched: bool                         # decode chunks independently: no prompt, no seek
    jitter: int                           # numeric differences from the reference; 0 = none
    temperatures: tuple[float, ...] = TUPLE
    ratio_threshold: float | None = 2.4
    logprob_threshold: float | None = -1.0
    no_speech_threshold: float | None = 0.6
    beam: int = 1
    condition_on_previous_text: bool = True
    vad_onset: float | None = None
    timestamps: bool = True


RUNTIMES = {
    "openai": Config("openai", "text", False, 0),
    "faster sequential": Config("faster sequential", "text", False, 1, beam=5),
    "faster batched": Config("faster batched", "text", True, 1, beam=5, vad_onset=0.5, timestamps=False,
                             condition_on_previous_text=False),
    "transformers": Config("transformers", "token_bytes", False, 2, temperatures=(0.0,), ratio_threshold=None,
                           logprob_threshold=None, no_speech_threshold=None, condition_on_previous_text=False),
}


def options(c: Config) -> Options:
    ratio = text_ratio if c.ratio_unit == "text" else (lambda ids: token_byte_ratio(ids, VOCAB_SIZE))
    return Options(beam=c.beam, temperatures=c.temperatures, ratio_of_ids=ratio, timestamps=c.timestamps, jitter=c.jitter,
                   thresholds=Thresholds(c.ratio_threshold, c.logprob_threshold, c.no_speech_threshold),
                   condition_on_previous_text=c.condition_on_previous_text)


def _chunks(rec: Recording, vad: bool):
    """Pieces of at most 30 s as (offset, Recording). With VAD they end between spans; else every 30 s."""
    if vad:
        spans = sorted([(u.start, u.end) for u in rec.utterances] + [(a, b) for a, b, *_ in rec.noises])
        cuts = [0.0]
        for i, (a, b) in enumerate(spans):
            while b - cuts[-1] > 30 and a > cuts[-1] + 30:
                cuts.append(cuts[-1] + 30)
            if b - cuts[-1] > 30:
                cuts.append(a)
            while b - cuts[-1] > 30:                       # one span longer than a window
                cuts.append(cuts[-1] + 30)
    else:
        cuts = [30.0 * k for k in range(int(rec.duration // 30) + 1)]
    for a, b in zip(cuts, cuts[1:] + [rec.duration]):
        if b > a:
            yield a, replace(rec, duration=b - a, pieces=(),
                             utterances=tuple(replace(u, start=u.start - a, end=u.end - a) for u in rec.utterances
                                              if u.end > a and u.start < b),
                             noises=tuple((s - a, e - a, k, v) for s, e, k, v in rec.noises if e > a and s < b))


def run(c: Config, rec: Recording):
    """Return (segments in file time, log rows)."""
    heard = apply_vad(rec, c.vad_onset) if c.vad_onset is not None else rec
    o = options(c)
    if not c.batched:
        return transcribe(heard, o)
    segments, log = [], []
    for k, (offset, piece) in enumerate(_chunks(heard, c.vad_onset is not None)):
        attempts = tokens = 0
        for t in c.temperatures:
            d = decode(piece, 0, [], t, c.beam, timestamps=c.timestamps, jitter=c.jitter, chunk=k + 1)
            ids = [i for i in d.tokens if i < EOT]
            s = Signals(o.ratio_of_ids(ids), avg_logprob(d.logprobs), d.no_speech)
            attempts, tokens = attempts + 1, tokens + len(d.tokens)
            if silence_guard(s, o.thresholds) or not needs_fallback(s, o.thresholds):
                break
        skipped = should_skip(s, o.thresholds)
        if ids and not skipped:
            cut = cut_window(d.tokens, round(piece.duration * 100)).segments
            if sum(len(x[2]) for x in cut) < len(ids):       # no seek here, so the unfinished text is kept
                cut.append((cut[-1][1], piece.duration, tuple(ids[sum(len(x[2]) for x in cut):])))
            segments += [(heard.original(offset + a), heard.original(offset + b), to_text(w).split()) for a, b, w in cut]
        log.append({"seek": round(offset * 100), "temperature": t, "attempts": attempts, "decoded_tokens": tokens,
                    "skipped": skipped})
    return segments, log


def simulated_seconds(log, batched: bool, encoder=0.20, per_token=0.004, batch=8) -> float:
    """Assumed cost: one encoder pass per window, decoder time per token, ideal batching. Not a benchmark."""
    total = len(log) * encoder + per_token * sum(r["decoded_tokens"] for r in log)
    return total / batch if batched else total
