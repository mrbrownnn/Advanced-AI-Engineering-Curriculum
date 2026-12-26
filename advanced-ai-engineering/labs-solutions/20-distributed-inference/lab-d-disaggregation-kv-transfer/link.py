"""Provided. A fake link for the tests and a real one between two local processes (Gloo)."""
from __future__ import annotations

import os
import tempfile

import torch
import torch.distributed as dist


class FakeLink:
    """Simulated time. One layer at a time; layers are sent while the prefill goes on."""

    def __init__(self, layer_compute_s: float, layer_send_s: float, setup_s: float):
        self.t, self.free = 0.0, 0.0
        self.c, self.x, self.setup = layer_compute_s, layer_send_s, setup_s
        self.computed, self.sent = [], []

    def clock(self):
        return self.t

    def compute(self, i):
        self.t += self.c
        self.computed.append(i)

    def send(self, i):
        assert i in self.computed, f"HINT: layer {i} was sent before it was computed."
        self.sent.append(i)
        self.free = max(self.t, self.free) + self.x

    def confirm(self):
        self.t = max(self.t, self.free) + self.setup


class GlooLink:
    """Rank 0 sends layers to rank 1. Rank 1 answers with one small message when it has them all."""

    def __init__(self, layers: int, bytes_per_layer: int):
        self.buffers = [torch.ones(bytes_per_layer // 4) * i for i in range(layers)]
        self.pending, self.ack = [], torch.zeros(1)

    def send(self, i):
        self.pending.append(dist.isend(self.buffers[i], 1, tag=i))

    def confirm(self):
        for p in self.pending:
            p.wait()
        self.pending.clear()
        dist.recv(self.ack, 1, tag=9999)

    def receive_all(self):
        """Rank 1: take every layer, then confirm. Raises if a layer has the wrong content."""
        for w in [dist.irecv(b, 0, tag=i) for i, b in enumerate(self.buffers)]:
            w.wait()
        dist.send(self.ack, 0, tag=9999)
        for i, b in enumerate(self.buffers):
            if b[0] != i or b[-1] != i:
                raise RuntimeError(f"layer {i} arrived with wrong content")
            b.zero_()


def _process(rank, path, fn, args, queue):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    result = fn(rank, *args)
    dist.barrier()
    if rank == 0:
        queue.put(result)
    dist.destroy_process_group()


def run_pair(fn, *args):
    """Run fn(rank, *args) in two new processes. Return what rank 0 returned (plain data)."""
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.SimpleQueue()
    with tempfile.TemporaryDirectory() as tmp:
        c = torch.multiprocessing.spawn(_process, (os.path.join(tmp, "store"), fn, args, queue), nprocs=2, join=False)
        result = None
        done = False
        while not done:                     # read while waiting: a full pipe would block rank 0
            done = c.join(timeout=0.05)
            if not queue.empty():
                result = queue.get()
    return result
