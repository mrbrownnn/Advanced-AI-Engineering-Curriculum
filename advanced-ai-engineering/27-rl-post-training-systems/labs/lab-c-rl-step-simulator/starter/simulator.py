"""Synchronous and asynchronous RL steps as a discrete-event simulation. You write this file.

Trajectory number `index` (0-based) always has length lengths[index], so two runs see the
same work. One slot decodes one trajectory at cfg.rate tokens/s. An update takes
cfg.train_gpu_seconds divided by the number of training GPUs, whatever the lengths are.
Times start at 0. Return a world.Run.
"""
from __future__ import annotations

from world import Config, Run, Trajectory


def run_sync(cfg: Config, lengths, steps: int, placement: str) -> Run:
    """`steps` synchronous steps: generate B trajectories, update, push weights, repeat.

    placement "colocated"      all GPUs generate, then all GPUs train; the push uses
                               local_bandwidth
    placement "disaggregated"  rollout_gpus generate, the others train; the push uses
                               link_bandwidth
    Step k uses trajectories k*B to (k+1)*B - 1. They start in index order, each as soon as
    a slot is free. The update starts when the last one ends. Weights are pushed after
    every cfg.sync_every-th update. The next step starts after the push.
    """
    raise NotImplementedError("HINT: keep a heap with the time at which each slot becomes free.")


def run_async(cfg: Config, lengths, steps: int, eta: int) -> Run:
    """Generation and training overlap. Always disaggregated. Stop after `steps` updates.

    - A free slot starts the next trajectory as soon as can_start allows it. The trainer's
      version counts updates whose push (if any) has ended.
    - A finished trajectory goes to the pool. When the trainer is idle and the pool holds
      at least B, it takes the B that finished first and starts an update.
    - The push follows the update. The trainer waits for it. Decoding continues, and the
      rollout weights change at the moment the push ends (AReaL's interruptible workers).
      Without a push, the update counts at once but the rollout weights stay old.
    - version_start and version_end are the ROLLOUT weights, consumed_by is the version the
      trainer has when it takes the batch.
    - When two things happen at the same time, handle finished trajectories first, in
      index order, one by one.
    `lengths` must hold enough work. Trajectories that never finish are not recorded.
    """
    raise NotImplementedError("HINT: two event types are enough: a trajectory ends, a push ends.")


def staleness(t: Trajectory) -> tuple[int, int]:
    """(generation staleness, waiting staleness) of a consumed trajectory, in versions."""
    raise NotImplementedError("HINT: split at the moment the trajectory finished.")
