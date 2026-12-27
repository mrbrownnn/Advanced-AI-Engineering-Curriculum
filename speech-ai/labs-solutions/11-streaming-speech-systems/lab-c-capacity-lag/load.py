"""PROVIDED. Assumed compute costs and a load generator. Read it; do not edit it.

ALL TIMES ARE SIMULATED from the constants below. They are hypothetical, not measurements.
One device. Every stream sends C seconds of audio per update, in real time, with a random phase.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

ENCODER_S = 0.12             # t_e: the window is padded, so it does not depend on the buffer
DECODER_BASE_S = 0.02        # fixed part of t_d
PER_WORD_S = 0.0018          # per word decoded from the buffer
PER_PROMPT_WORD_S = 0.0003   # per word of committed text in the decoder prompt
PROMPT_LIMIT = 40            # words of prompt that still help; more add cost only
WORDS_PER_S = 2.5
JITTER = 0.10                # relative standard deviation of one update's time


@dataclass(frozen=True)
class Job:
    stream: int
    ready: float             # the audio of this update is complete, seconds
    te: float                # encoder seconds, on an idle device, alone in its batch
    td: float                # decoder seconds
    buffer_s: float = 0.0    # what a dashboard would show for this stream

    @property
    def service(self) -> float:
        return self.te + self.td


@dataclass(frozen=True)
class Done:
    job: Job
    start: float
    finish: float
    batch: int               # number of jobs that ran together

    @property
    def lag(self) -> float:
        """From audio complete to result ready."""
        return self.finish - self.job.ready


def batch_seconds(jobs) -> float:
    """Assumed: the longest job in full, plus 35% of each other job."""
    s = sorted((j.service for j in jobs), reverse=True)
    return s[0] + 0.35 * sum(s[1:])


def make_jobs(session_class, streams, chunk_s, minutes=20.0, trim_s=15.0, speech_share=1.0, vad=False, seed=0):
    """Jobs of all streams, sorted by ready time. With `vad`, updates in silence cost nothing
    and are not sent. Talk and silence alternate in spells of about 4 s."""
    jobs = []
    for n in range(streams):
        rng = random.Random(f"{seed}/{n}")
        session, t, talking = session_class(chunk_s, trim_s), rng.uniform(0, chunk_s), True
        for _ in range(int(minutes * 60 / chunk_s)):
            t += chunk_s
            if rng.random() < chunk_s / 4.0:
                talking = rng.random() < speech_share
            if vad and not talking:
                continue
            words = session.on_update(talking)
            te = ENCODER_S * max(0.2, rng.gauss(1, JITTER))
            td = (DECODER_BASE_S + PER_WORD_S * words["decoded"] + PER_PROMPT_WORD_S * words["prompt"]) \
                * max(0.2, rng.gauss(1, JITTER))
            jobs.append(Job(n, t, te, td, session.buffer_s))
    return sorted(jobs, key=lambda j: j.ready)


def coalescing_lag(streams, chunk_s, service_s, minutes=20.0):
    """A different client: when a stream is late, its next update takes ALL waiting audio, for
    the same padded-window cost. Returns [(time, lag of the oldest audio in the update)]."""
    taken = [chunk_s * n / streams for n in range(streams)]      # audio already processed, per stream
    clock, out = 0.0, []
    while clock < minutes * 60:
        n = min(range(streams), key=lambda s: taken[s])
        clock = max(clock, taken[n] + chunk_s)
        oldest, taken[n] = taken[n] + chunk_s, clock             # the first full chunk was ready then
        clock += service_s
        out.append((oldest, clock - oldest))
    return out
