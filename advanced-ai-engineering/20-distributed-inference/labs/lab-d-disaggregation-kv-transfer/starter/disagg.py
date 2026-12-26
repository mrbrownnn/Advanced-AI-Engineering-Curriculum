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
    raise NotImplementedError("HINT: the next request goes to the replica that is free first.")


def schedule_link(chunks, bandwidth: float) -> list[float]:
    """End time of each chunk, in input order. A chunk is (ready_s, bytes).

    The link sends one chunk at a time, in order of ready time (input order on a tie), and never
    idles while a chunk is ready.
    """
    raise NotImplementedError("HINT: keep one time from which the link is free, whoever sends.")


def kv_ready_times(requests, prefills, cfg: DisaggConfig) -> list[float]:
    """When the KV of each request is usable at the decode side.

    Bytes: bytes_per_token * (prompt_tokens - cached_tokens).
    layerwise: cfg.layers equal chunks; chunk k is ready when (k+1)/layers of the prefill is done.
    Otherwise: one chunk, ready at the end of the prefill.
    setup_s is added once per request, after its last byte. All requests share the link.
    """
    raise NotImplementedError(
        "HINT: put the chunks of ALL requests into one schedule_link call, then take the "
        "last one of each request.")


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
    raise NotImplementedError(
        "HINT: three stages, each a function you have. A lost transfer changes one field "
        "of an EngineJob.")
