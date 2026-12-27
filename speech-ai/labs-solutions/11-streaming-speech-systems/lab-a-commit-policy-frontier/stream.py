"""PROVIDED. The real-time loop around your commit policy. Read it; do not edit it.

Simulated clock. An update starts when C seconds of new audio exist and the previous update
is finished. A late update takes all audio that has arrived, so a slow device makes
larger chunks. The display shows committed words followed by the policy's unstable tail.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from toy_recognizer import ToyRecognizer, compute_time


@dataclass
class Run:
    commits: list = field(default_factory=list)      # (Word, time the user sees it as committed)
    displays: list = field(default_factory=list)     # list[str] per update: committed + tail
    updates: list = field(default_factory=list)      # {"now", "tc", "buffer_s"}

    @property
    def texts(self) -> list[str]:
        return [w.text for w, _ in self.commits]


class FixedDelay:
    """Stand-in for a delayed-streams model: a word is written `delay_s` after it ends."""

    def __init__(self, delay_s):
        self.delay_s, self.last = delay_s, 0.0

    def update(self, hyp, now):
        new = [w for w in hyp.words if (w.start + w.end) / 2 > self.last and w.end <= now - self.delay_s]
        if new:
            self.last = new[-1].end
        return new, []

    def finish(self, hyp, now):
        self.delay_s, keep = -1.0, self.delay_s
        out = self.update(hyp, now)[0]
        self.delay_s = keep
        return out


def run_stream(rec: ToyRecognizer, policy, chunk_s, trim_s=15.0, transport_s=0.05, vad_finish_s=None) -> Run:
    """Stream the recording. `trim_s=None` never trims. `vad_finish_s`: when an (ideal) VAD has
    seen that much silence, finalise the pending words and skip updates until speech returns."""
    run, speech = Run(), rec.speech
    end = speech[-1].end + 1.5
    audio, finish, start, idle = 0.0, 0.0, 0.0, False
    committed = []
    while audio < end:
        audio = max(audio + chunk_s, finish)
        heard = [w for w in speech[-1:] if w.start < audio] or [w for w in speech if w.start < audio][-1:]
        silent = vad_finish_s is not None and heard and audio - heard[-1].end >= vad_finish_s
        if silent and idle:
            continue
        hyp = rec.decode(start, audio)
        tc = compute_time(len(hyp.words))
        finish = audio + tc
        if silent:
            new, tail, idle = policy.finish(hyp, audio), [], True
        else:
            (new, tail), idle = policy.update(hyp, audio), False
        committed += new
        run.commits += [(w, finish + transport_s) for w in new]
        run.displays.append([w.text for w in committed] + [w.text for w in tail])
        run.updates.append({"now": audio, "tc": tc, "buffer_s": audio - start})
        if trim_s is not None and audio - start > trim_s and committed:
            start = max(start, committed[-1].end)     # drop audio that is already committed
    if not idle:
        new = policy.finish(rec.decode(start, audio), audio)
        run.commits += [(w, finish + transport_s) for w in new]
        run.displays.append([w.text for w in committed + new])
    return run
