"""Provided. A SIMULATED replica: continuous batching, reserved KV, chunked prefill, no real time.

Each step runs one token for every decoding request, plus at most `prefill_budget` prompt tokens,
shortest remaining prompt first. The step lasts
    max(FLOPs / flops_per_s, bytes / hbm_bytes_per_s) + network + overhead_s.
This is the same bytes model as the Lesson 24.1 screen, so agreement with the screen on a fixed-length stream
checks the code and the boundary. It is not evidence about a GPU. What the screen does NOT contain
is prefill, queueing, mixed lengths, reserved output tokens, and the overhead.

prefill_budget=None means that another replica did the prefill: a request can decode when admitted.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Record:
    kind: str
    arrival_s: float
    ttft_s: float        # inf if no token arrived before the simulation stopped
    tpot_s: float        # mean gap after the first token; inf if the request did not finish


@dataclass(frozen=True)
class Telemetry:
    """Time-weighted means after the warm-up."""
    running: float               # admitted requests
    kv_occupancy: float          # reserved share of the KV pool
    blocked_by_kv: float         # share of time the head of the queue waits for KV
    blocked_by_scheduler: float  # share of time it waits for a slot
    prefill_busy: float          # share of time the prefill budget is used up
    bandwidth_s: float           # mean per step: bytes / hbm_bytes_per_s
    compute_s: float             # mean per step: FLOPs / flops_per_s
    network_s: float             # mean per step
    step_s: float                # mean per step


def simulate(candidate, requests, scheduler_cap: int, prefill_budget: int | None = 512,
             warmup_s: float = 40.0, stop_s: float = 200.0, overhead_s: float = 0.002):
    """Returns (records of ALL requests, Telemetry between warmup_s and stop_s)."""
    c = candidate
    pool = c.kv_pool_bytes // c.kv_bytes_per_token
    waiting, arriving = deque(), deque(sorted(requests, key=lambda r: r.arrival_s))
    order = {id(r): i for i, r in enumerate(requests)}
    first, done = {}, {}
    prefilling: list = []        # heap of [remaining prompt, index, request]
    finishing: list = []         # heap of (step, index, request)
    clock, step, reserved, admitted, decoding, context = 0.0, 0, 0, 0, 0, 0
    sums, seen, steps = [0.0] * 5, 0.0, 0
    terms = [0.0] * 4
    while clock < stop_s:
        while arriving and arriving[0].arrival_s <= clock:
            waiting.append(arriving.popleft())
        blocked = None
        while waiting:
            r = waiting[0]
            if admitted >= scheduler_cap:
                blocked = "scheduler"
                break
            if reserved + r.prompt + r.output > pool:
                blocked = "kv"
                break
            waiting.popleft()
            admitted += 1
            reserved += r.prompt + r.output
            heapq.heappush(prefilling, [r.prompt, order[id(r)], r])
        if not admitted:
            if not arriving:
                break
            clock = max(clock, arriving[0].arrival_s)
            continue

        starts, budget, prompt_tokens, prompt_context = [], prefill_budget, 0, 0
        if prefill_budget is None:
            starts, prefilling = [r for _, _, r in prefilling], []
        else:
            while prefilling and budget:
                remaining, i, r = prefilling[0]
                take = min(remaining, budget)
                budget -= take
                prompt_tokens += take
                prompt_context += take * (r.prompt - remaining + take // 2)
                if take == remaining:
                    heapq.heappop(prefilling)
                    starts.append(r)
                else:
                    prefilling[0][0] = remaining - take
        flops = ((decoding + prompt_tokens) * c.matmul_flops_per_token
                 + (context + prompt_context) * c.context_flops_per_token)
        t_bytes = (c.weight_read_bytes(decoding + prompt_tokens) + context * c.kv_bytes_per_token) / c.hbm_bytes_per_s
        t_flops = flops / c.flops_per_s
        t_net = 0.0
        if c.network_bytes_per_token:
            t_net = c.gamma * (decoding + prompt_tokens) / c.gpus * c.network_bytes_per_token / c.network_bytes_per_s
        length = max(t_bytes, t_flops) + t_net + overhead_s
        clock += length
        if clock > warmup_s:
            seen += length
            steps += 1
            for k, x in enumerate((admitted, reserved / pool, blocked == "kv", blocked == "scheduler", budget == 0)):
                sums[k] += x * length
            for k, x in enumerate((t_bytes, t_flops, t_net, length)):
                terms[k] += x
        context += decoding                     # every decoding request retained one more token
        while finishing and finishing[0][0] == step:
            _, i, r = heapq.heappop(finishing)
            done[i] = clock
            decoding -= 1
            admitted -= 1
            context -= r.prompt + r.output
            reserved -= r.prompt + r.output
        for r in starts:                        # the last prompt chunk also yields the first token
            i = order[id(r)]
            first[i] = clock
            if r.output == 1:
                done[i] = clock
                admitted -= 1
                reserved -= r.prompt + r.output
            else:
                decoding += 1
                context += r.prompt + 1
                heapq.heappush(finishing, (step + r.output - 1, i, r))
        step += 1
    inf = float("inf")
    records = [Record(r.kind, r.arrival_s, first.get(i, inf) - r.arrival_s,
                      (done[i] - first[i]) / max(1, r.output - 1) if i in done else inf)
               for i, r in enumerate(requests)]
    seen, steps = seen or 1.0, steps or 1
    return records, Telemetry(*(x / seen for x in sums), *(x / steps for x in terms))
