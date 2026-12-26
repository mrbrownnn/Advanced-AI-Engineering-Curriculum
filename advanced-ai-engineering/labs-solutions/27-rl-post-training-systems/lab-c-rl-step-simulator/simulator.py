"""Synchronous and asynchronous RL steps as a discrete-event simulation. Reference."""
from __future__ import annotations

import heapq

from accounting import can_start, sync_seconds
from world import Config, Run, Trajectory, Update


def run_sync(cfg: Config, lengths, steps: int, placement: str) -> Run:
    colocated = placement == "colocated"
    slots = (cfg.gpus if colocated else cfg.rollout_gpus) * cfg.slots_per_gpu
    train = cfg.train_gpu_seconds / (cfg.gpus if colocated else cfg.gpus - cfg.rollout_gpus)
    push = sync_seconds(cfg.model_bytes, cfg.local_bandwidth if colocated else cfg.link_bandwidth)
    run, now, weights = Run(f"sync {placement}", slots, cfg.batch), 0.0, 0
    for version in range(steps):
        free = [now] * slots
        done = []
        for index in range(version * cfg.batch, (version + 1) * cfg.batch):
            start = heapq.heappop(free)
            end = start + lengths[index] / cfg.rate
            heapq.heappush(free, end)
            done.append(Trajectory(index, int(lengths[index]), start, end, weights, weights, version))
        done.sort(key=lambda t: (t.end, t.index))
        run.trajectories += done
        end = done[-1].end + train
        now = end
        if (version + 1) % cfg.sync_every == 0:
            now, weights = end + push, version + 1
        run.updates.append(Update(version, done[-1].end, end, now))
    return run


def run_async(cfg: Config, lengths, steps: int, eta: int) -> Run:
    slots = cfg.rollout_gpus * cfg.slots_per_gpu
    train = cfg.train_gpu_seconds / (cfg.gpus - cfg.rollout_gpus)
    push = sync_seconds(cfg.model_bytes, cfg.link_bandwidth)
    run = Run(f"async eta={eta}", slots, cfg.batch)
    now, version, weights, started, busy, training = 0.0, 0, 0, 0, 0, False
    pool: list[Trajectory] = []
    events: list[tuple] = []
    while version < steps:
        while busy < slots and started < len(lengths) and can_start(started + 1, version, cfg.batch, eta):
            t = Trajectory(started, int(lengths[started]), now, now + lengths[started] / cfg.rate, weights, -1)
            heapq.heappush(events, (t.end, 0, started, t))
            started, busy = started + 1, busy + 1
        if not training and len(pool) >= cfg.batch:
            for t in pool[:cfg.batch]:
                t.consumed_by = version
            del pool[:cfg.batch]
            end = now + train
            pushed = end + (push if (version + 1) % cfg.sync_every == 0 else 0.0)
            update = Update(version, now, end, pushed)
            heapq.heappush(events, (pushed, 1, version, update))
            training = True
        now, kind, _, item = heapq.heappop(events)
        if kind == 0:
            item.version_end = weights
            busy -= 1
            pool.append(item)
            run.trajectories.append(item)
        else:
            run.updates.append(item)
            version, training = version + 1, False
            if version % cfg.sync_every == 0:
                weights = version
    return run


def staleness(t: Trajectory) -> tuple[int, int]:
    return t.version_end - t.version_start, t.consumed_by - t.version_end
