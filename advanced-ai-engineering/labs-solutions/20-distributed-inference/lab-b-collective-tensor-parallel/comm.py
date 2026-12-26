"""Provided. Two groups with the same interface: threads (tests) and Gloo processes (measurement)."""
from __future__ import annotations

import os
import tempfile
import threading
import time

import torch


class ThreadGroup:
    """Ranks are threads in one process. Deterministic results; its times mean nothing."""

    def __init__(self, rank, size, shared):
        self.rank, self.size, self._shared, self.log = rank, size, shared, []

    def _exchange(self, t):
        slots, barrier = self._shared
        slots[self.rank] = t
        barrier.wait()
        parts = list(slots)
        barrier.wait()
        return parts

    def all_reduce(self, t):
        self.log.append(("all_reduce", t.numel() * t.element_size()))
        return sum(self._exchange(t))

    def all_gather(self, t):
        self.log.append(("all_gather", t.numel() * t.element_size() * self.size))
        return torch.cat(self._exchange(t), dim=-1)


def run_threads(size: int, fn) -> list:
    """Run fn(group) on `size` ranks. Return the results in rank order. Re-raise the first error."""
    shared, out, errors = ([None] * size, threading.Barrier(size, timeout=20)), [None] * size, []

    def work(rank):
        try:
            out[rank] = fn(ThreadGroup(rank, size, shared))
        except threading.BrokenBarrierError:
            errors.append((1, "HINT: the ranks made different numbers of collective calls."))
        except Exception as e:  # noqa: BLE001
            errors.append((0, e))
            shared[1].abort()

    threads = [threading.Thread(target=work, args=(r,)) for r in range(size)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        first = min(errors, key=lambda e: e[0])[1]
        raise first if isinstance(first, Exception) else RuntimeError(first)
    return out


class GlooGroup:
    """Ranks are processes on this machine. log holds (op, bytes, seconds spent in the call)."""

    def __init__(self, rank, size, align=False):
        self.rank, self.size, self.align, self.log = rank, size, align, []

    def barrier(self):
        torch.distributed.barrier()

    def all_reduce(self, t):
        """With align=True the ranks meet first, so waiting for a late rank is not in the time."""
        if self.align:
            self.barrier()
        t = t.clone()
        start = time.perf_counter()
        torch.distributed.all_reduce(t)
        self.log.append(("all_reduce", t.numel() * t.element_size(), time.perf_counter() - start))
        return t

    def all_gather(self, t):
        start = time.perf_counter()
        parts = [torch.empty_like(t) for _ in range(self.size)]
        torch.distributed.all_gather(parts, t.contiguous())
        self.log.append(("all_gather", t.numel() * t.element_size() * self.size, time.perf_counter() - start))
        return torch.cat(parts, dim=-1)


def _process(rank, size, path, fn, args, queue):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=size)
    result = fn(GlooGroup(rank, size), *args)
    torch.distributed.barrier()
    queue.put((rank, result))
    torch.distributed.destroy_process_group()


def run_processes(size: int, fn, *args) -> list:
    """Run fn(group, *args) in `size` new processes. fn must be a module-level function.

    Results must be plain Python data. They come back in rank order.
    """
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.SimpleQueue()
    with tempfile.TemporaryDirectory() as tmp:
        c = torch.multiprocessing.spawn(_process, (size, os.path.join(tmp, "store"), fn, args, queue),
                                        nprocs=size, join=False)
        out = {}
        while len(out) < size:                  # read first: a full pipe would block the ranks
            if not queue.empty():
                rank, result = queue.get()
                out[rank] = result
            elif c.join(timeout=0.05) and queue.empty():
                break
        while not c.join():
            pass
    return [out[r] for r in range(size)]
