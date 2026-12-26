"""Simulated multimodal service (given, do not edit). A model, not a measurement.

run(config) replays 5 dense batches of 8 requests and returns telemetry. Stages per batch:
host preprocessing on cpu_workers -> encoder (one device, images in order, padded to the
most images any request in the batch has) -> prefill (padded to the longest request).
Decoder KV comes from a block pool; requests that do not fit wait for another round.
Encoder activations are one contiguous allocation from a framework allocator that holds
up to device_mib, next to a cache of encoder outputs. If that allocation fails, the batch
is an OOM and is retried one image at a time after a restart penalty.
"""
from __future__ import annotations

import random

BATCH, BATCHES, TEXT_POSITIONS = 8, 5, 200
KIB_PER_PATCH = 16
PREFILL_MS_PER_POSITION = 0.11
OOM_PENALTY_MS = 5000.0
ENTRY_MIB = 40
OUTPUT_MIB, OUTPUT_ENTRIES = 8, 16


class Arena:
    """Toy framework allocator: first fit over one address range of limit MiB."""

    def __init__(self, limit_mib: int):
        self.limit, self.live, self.high_water = limit_mib, {}, 0
        self._next = 0

    def alloc(self, size: int):
        offset = 0
        for start, length in sorted(self.live.values()):
            if start - offset >= size:
                break
            offset = max(offset, start + length)
        if offset + size > self.limit:
            return None
        self._next += 1
        self.live[self._next] = (offset, size)
        self.high_water = max(self.high_water, offset + size)
        return self._next

    def free(self, handle: int):
        del self.live[handle]

    def snapshot(self, failing_mib=None) -> dict:
        return {"limit_mib": self.limit, "reserved_mib": self.high_water,
                "allocated_mib": sum(s for _, s in self.live.values()),
                "live": sorted([list(v) for v in self.live.values()]), "failing_mib": failing_mib}


def _age(arena: Arena, entries: int, rng: random.Random):
    """History of a long-running process: the output cache filled up, then evicted."""
    if not entries:
        return
    handles = []
    while (h := arena.alloc(ENTRY_MIB)) is not None:
        handles.append(h)
    rng.shuffle(handles)
    for h in handles[entries:]:
        arena.free(h)


def run(config: dict) -> dict:
    c = config
    rng = random.Random(c.get("seed", 0))
    arena = Arena(c["device_mib"])
    _age(arena, c["aged_entries"], rng)
    outputs: list = []
    patches = int(4 * c["positions_per_image"] * (0.5 if c["half_patches"] else 1.0))
    counts = [c["images"]] * BATCH if not c["mixed_shapes"] else \
        [1] * (BATCH // 2) + [2 * c["images"] - 1] * (BATCH // 2)
    positions = [n * c["positions_per_image"] + TEXT_POSITIONS for n in counts]
    slots, images = BATCH * max(counts), sum(counts)
    ws_mib = slots * patches * KIB_PER_PATCH // 1024

    ttft, ooms, refusals, gaps, host_ms, enc_ms = [], 0, 0, [], [], []
    last_snapshot = arena.snapshot()
    used_positions = allocated_positions = 0
    for _ in range(BATCHES):
        jitter = rng.uniform(0.97, 1.03)
        prep = c["preprocess_ms"] * jitter
        clock, gap = 0.0, 0.0
        for i in range(images):
            ready = (i // c["cpu_workers"] + 1) * prep
            gap += max(0.0, ready - clock)
            clock = max(clock, ready)
            clock += patches * c["us_per_patch"] / 1000 * jitter
        padded_extra = (slots - images) * patches * c["us_per_patch"] / 1000 * jitter
        encoder = images * patches * c["us_per_patch"] / 1000 * jitter + padded_extra
        media_done = clock + padded_extra

        handle, penalty = arena.alloc(ws_mib), 0.0
        if handle is None:
            ooms += 1
            penalty = OOM_PENALTY_MS
            last_snapshot = arena.snapshot(failing_mib=ws_mib)
        else:
            arena.free(handle)
        for _ in range(images):
            if len(outputs) >= OUTPUT_ENTRIES:
                arena.free(outputs.pop(0))
            h = arena.alloc(OUTPUT_MIB)
            if h is not None:
                outputs.append(h)

        prefill = BATCH * max(positions) * PREFILL_MS_PER_POSITION * jitter
        first_done = media_done + penalty + prefill
        free_blocks = c["kv_capacity"] // c["kv_block"]
        round_no = 0
        for n in positions:
            need = -(-n // c["kv_block"])
            if need > free_blocks:
                round_no += 1
                refusals += 1
                free_blocks = c["kv_capacity"] // c["kv_block"]
                if need > free_blocks:
                    raise ValueError("one request is larger than the whole KV pool")
            free_blocks -= need
            used_positions += n
            allocated_positions += need * c["kv_block"]
            ttft.append(first_done + round_no * first_done)
        gaps.append(gap)
        host_ms.append(images * prep / c["cpu_workers"])
        enc_ms.append(encoder)

    mean = lambda v: round(sum(v) / len(v), 1)
    ttft.sort()
    if ooms == 0:
        last_snapshot = arena.snapshot()
    return {
        "ttft_p95_ms": round(ttft[int(0.95 * len(ttft)) - 1], 1),
        "oom_count": ooms,
        "kv_refusals": refusals,
        "encoder_ms_per_batch": mean(enc_ms),
        "encoder_slots_per_batch": slots,
        "images_per_batch": images,
        "padded_over_valid": round(slots / images, 3),
        "kv_valid_positions_per_batch": sum(positions),
        "kv_capacity_positions": c["kv_capacity"],
        "kv_block_waste_share": round(1 - used_positions / allocated_positions, 3),
        "host_ms_per_batch": mean(host_ms),
        "device_idle_ms_per_batch": mean(gaps),
        "snapshot": last_snapshot,
    }
