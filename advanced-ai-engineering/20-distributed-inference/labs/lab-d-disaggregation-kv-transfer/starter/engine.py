"""Provided. One replica with continuous batching and chunked prefill (Lesson 4.3). Simulated time.

An iteration gives one token to every decoding sequence and spends up to chunk_tokens on the
oldest prefills. It lasts
    base_s + per_sequence_s * decoding + prefill tokens / prefill_tokens_per_s.
The constants are assumptions. A colocated replica and a decode replica use the same engine. A
decode replica normally gets jobs with prefill_tokens = 0.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Times:
    base_s: float = 0.010
    per_sequence_s: float = 0.0002
    prefill_tokens_per_s: float = 20_000
    max_sequences: int = 64


@dataclass
class EngineJob:
    rid: int
    ready_s: float            # the job may be admitted from this time on
    prefill_tokens: int       # tokens this replica must prefill first
    output_tokens: int
    admit_s: float | None = None    # start of its first iteration
    first_s: float | None = None    # end of the iteration that made its first token
    finish_s: float | None = None


def run_replica(jobs: list[EngineJob], chunk_tokens: int, times: Times = Times()) -> None:
    """Fill admit_s, first_s and finish_s of every job. Jobs are admitted in order of ready_s."""
    waiting = deque(sorted(jobs, key=lambda j: (j.ready_s, j.rid)))
    prefilling, decoding, now = deque(), [], 0.0      # lists of [job, tokens left]
    while waiting or prefilling or decoding:
        if not prefilling and not decoding:
            now = max(now, waiting[0].ready_s)
        while waiting and waiting[0].ready_s <= now and len(prefilling) + len(decoding) < times.max_sequences:
            job = waiting.popleft()
            job.admit_s = now
            if job.prefill_tokens:
                prefilling.append([job, job.prefill_tokens])
            else:
                decoding.append([job, job.output_tokens])
        budget, finished_prefill = chunk_tokens, []
        while prefilling and budget:
            used = min(budget, prefilling[0][1])
            budget -= used
            prefilling[0][1] -= used
            if prefilling[0][1] == 0:
                finished_prefill.append(prefilling.popleft()[0])
        now += times.base_s + times.per_sequence_s * len(decoding) + (chunk_tokens - budget) / times.prefill_tokens_per_s
        for entry in decoding:
            entry[1] -= 1
            if entry[0].first_s is None:
                entry[0].first_s = now
            if entry[1] == 0:
                entry[0].finish_s = now
        decoding = [e for e in decoding if e[1]]
        for job in finished_prefill:                  # the last chunk also gives the first token
            job.first_s = now
            if job.output_tokens == 1:
                job.finish_s = now
            else:
                decoding.append([job, job.output_tokens - 1])
