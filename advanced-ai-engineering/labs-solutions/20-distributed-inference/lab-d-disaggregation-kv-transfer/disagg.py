"""A prefill pool, one shared link, and a decode pool (Lesson 20.5). You write this file."""
from __future__ import annotations

import heapq
from dataclasses import dataclass

from engine import EngineJob, Times, run_replica
from workload import Outcome


@dataclass(frozen=True)
class DisaggConfig:
    prefill_replicas: int
    decode_replicas: int
    bandwidth: float                     # bytes/s of the ONE link that the whole prefill pool shares
    layerwise: bool = True
    bytes_per_token: float = 327_680     # Lesson 20.1 model
    layers: int = 80
    setup_s: float = 0.005
    recompute_chunk: int = 512           # chunk size when a decode replica must prefill
    times: Times = Times()


def prefill_pool(requests, replicas: int, tokens_per_s: float) -> list[tuple[float, float]]:
    """(start, end) of each prefill, in request order. Requests are in order of arrival.

    First come, first served. A replica runs one prefill at a time, for prefill_tokens / tokens_per_s.
    """
    free, out = [0.0] * replicas, []
    for r in requests:
        start = max(r.arrival_s, heapq.heappop(free))
        end = start + r.prefill_tokens / tokens_per_s
        heapq.heappush(free, end)
        out.append((start, end))
    return out


def schedule_link(chunks, bandwidth: float) -> list[float]:
    """End time of each chunk, in input order. A chunk is (ready_s, bytes).

    The link sends one chunk at a time, in order of ready time (input order on a tie), and never
    idles while a chunk is ready.
    """
    ends, free = [0.0] * len(chunks), 0.0
    for i in sorted(range(len(chunks)), key=lambda i: chunks[i][0]):
        ready, size = chunks[i]
        free = max(free, ready) + size / bandwidth
        ends[i] = free
    return ends


def kv_ready_times(requests, prefills, cfg: DisaggConfig) -> list[float]:
    """When the KV of each request is usable at the decode side.

    Bytes: bytes_per_token * (prompt_tokens - cached_tokens).
    layerwise: cfg.layers equal chunks; chunk k is ready when (k+1)/layers of the prefill is done.
    Otherwise: one chunk, ready at the end of the prefill.
    setup_s is added once per request, after its last byte. All requests share the link.
    """
    n, chunks = cfg.layers if cfg.layerwise else 1, []
    for r, (start, end) in zip(requests, prefills):
        size = cfg.bytes_per_token * (r.prompt_tokens - r.cached_tokens)
        chunks += [(start + (end - start) * (k + 1) / n, size / n) for k in range(n)]
    ends = schedule_link(chunks, cfg.bandwidth)
    return [max(ends[i * n:(i + 1) * n]) + cfg.setup_s for i in range(len(requests))]


def simulate_disagg(requests, cfg: DisaggConfig, failed=frozenset(), on_decode=frozenset()) -> list[Outcome]:
    """Run the fleet. Return one Outcome per request, in request order.

    on_decode  rids that skip the prefill pool and the link. A decode replica prefills their
               prefill_tokens itself, from the arrival time on.
    failed     rids whose KV turns out to be unusable when the transfer is complete. The link time is
               spent anyway. The decode replica then prefills prompt_tokens - cached_tokens itself.
    Decode replica: sort the jobs by (ready_s, rid) and deal them out in turn; use run_replica with
    cfg.recompute_chunk.
    parts      prefill_wait, prefill, transfer, admit_wait, first_step. For an on_decode request the
               first three are 0. With a recompute, first_step contains it.
    """
    pooled = [r for r in requests if r.rid not in on_decode]
    prefills = prefill_pool(pooled, cfg.prefill_replicas, cfg.times.prefill_tokens_per_s)
    ready = kv_ready_times(pooled, prefills, cfg)
    stage = {r.rid: (p, t) for r, p, t in zip(pooled, prefills, ready)}
    jobs = {}
    for r in requests:
        if r.rid in on_decode:
            jobs[r.rid] = EngineJob(r.rid, r.arrival_s, r.prefill_tokens, r.output_tokens)
        else:
            again = r.prompt_tokens - r.cached_tokens if r.rid in failed else 0
            jobs[r.rid] = EngineJob(r.rid, stage[r.rid][1], again, r.output_tokens)
    order = sorted(jobs.values(), key=lambda j: (j.ready_s, j.rid))
    for i in range(cfg.decode_replicas):
        run_replica(order[i::cfg.decode_replicas], cfg.recompute_chunk, cfg.times)
    out = []
    for r in requests:
        j = jobs[r.rid]
        (start, end), kv = stage.get(r.rid, ((r.arrival_s, r.arrival_s), r.arrival_s))
        parts = {"prefill_wait": start - r.arrival_s, "prefill": end - start, "transfer": kv - end,
                 "admit_wait": j.admit_s - kv, "first_step": j.first_s - j.admit_s}
        out.append(Outcome(r.rid, j.first_s - r.arrival_s, (j.finish_s - j.first_s) / max(1, j.output_tokens - 1), parts))
    return out
