"""The long-form loop: decode, guard, cut, move on. Uses your guards.py and seek.py.

It returns the segments in original file time and one log row per window.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from guards import Signals, Thresholds, avg_logprob, compression_ratio, needs_fallback, should_skip, silence_guard
from seek import cut_window
from toy_longform import EOT, WINDOW_FRAMES, Assume, Recording, decode, to_text

PROMPT_LIMIT = 223


def text_ratio(ids: list[int]) -> float:
    return compression_ratio(to_text(ids))


@dataclass(frozen=True)
class Options:
    beam: int = 5
    temperatures: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    thresholds: Thresholds = Thresholds()
    condition_on_previous_text: bool = True
    timestamps: bool = True
    initial_constraint: bool = True
    ratio_of_ids: object = text_ratio          # how this runtime measures compression
    jitter: int = 0
    assume: Assume = field(default_factory=Assume)


def transcribe(rec: Recording, opt: Options = Options()):
    segments, log = [], []
    seek, total = 0, round(rec.duration * 100)
    all_tokens: list[int] = []
    prompt_reset_since = 0
    while seek < total:
        frames = min(WINDOW_FRAMES, total - seek)
        prompt = all_tokens[prompt_reset_since:][-PROMPT_LIMIT:] if opt.condition_on_previous_text else []
        attempts, cost_tokens, guard_fired = 0, 0, False
        for temperature in opt.temperatures:
            d = decode(rec, seek, prompt, temperature, opt.beam, timestamps=opt.timestamps,
                       initial_constraint=opt.initial_constraint, assume=opt.assume, jitter=opt.jitter)
            text = [i for i in d.tokens if i < EOT]
            s = Signals(opt.ratio_of_ids(text), avg_logprob(d.logprobs), d.no_speech)
            attempts, cost_tokens = attempts + 1, cost_tokens + len(d.tokens)
            guard_fired = silence_guard(s, opt.thresholds)
            if guard_fired or not needs_fallback(s, opt.thresholds):
                break
        row = {"seek": seek, "temperature": temperature, "attempts": attempts, "decoded_tokens": cost_tokens,
               "ratio": s.ratio, "avg_logprob": s.avg_logprob, "no_speech": s.no_speech,
               "silence_guard": guard_fired, "prompt_tokens": len(prompt), "skipped": False, "text": to_text(text),
               "start": rec.original(seek / 100), "end": rec.original((seek + frames) / 100)}
        log.append(row)
        if should_skip(s, opt.thresholds):
            row.update(skipped=True, advance=frames, overlap=0.0, segments=[])
            seek += frames
            continue
        cut = cut_window(d.tokens, frames)
        kept = [(rec.original(seek / 100 + a), rec.original(seek / 100 + b), to_text(ids).split())
                for a, b, ids in cut.segments]
        segments += kept
        if temperature > 0.5:
            prompt_reset_since = len(all_tokens)
        all_tokens += [i for _, _, ids in cut.segments for i in ids]
        row.update(advance=cut.advance, overlap=(frames - cut.advance) / 100, segments=kept)
        seek += cut.advance
    return segments, log
