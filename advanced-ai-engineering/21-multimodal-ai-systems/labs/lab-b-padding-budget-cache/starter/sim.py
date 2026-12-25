"""Single-device batch server simulator (given, do not edit). SIMULATED costs, not measurements.

One device serves one batch at a time. Requests wait in the queue chosen by
batching.bucket_key. A queue is ready when it holds BATCH requests or its oldest request
has waited max_wait_ms. The free device takes the ready queue with the oldest request.

Assumed batch cost: overhead + crops x encoder cost + positions x prefill cost.
kernel="dense": crops and positions are the padded counts (every slot costs).
kernel="masked": only real crops and positions cost.
"""
from __future__ import annotations

import random

from batching import bucket_key
from padding import padded_slots, pooled_efficiency

BATCH = 4
OVERHEAD_MS = 10.0
MS_PER_CROP = 4.0
MS_PER_POSITION = 0.02
TEXT_POSITIONS = 200
IMAGE_POSITIONS = (576, 1222, 1948, 2691)  # Lesson 21.2, 1920x1080
IMAGE_CROPS = {576: 1, 1222: 1, 1948: 5, 2691: 1}


def make_trace(n: int, rate_rps: float, seed: int, mix=(0.6, 0.3, 0.1), multi_images: int = 5) -> list[dict]:
    """n requests with Poisson arrivals. mix = shares of (text, single image, multi image)."""
    rng = random.Random(seed)
    t, out = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate_rps) * 1000.0
        modality = rng.choices(("text", "image", "multi"), weights=mix)[0]
        images = {"text": 0, "image": 1, "multi": multi_images}[modality]
        sizes = [rng.choice(IMAGE_POSITIONS) for _ in range(images)]
        out.append({"id": i, "arrive_ms": t, "modality": modality,
                    "positions": TEXT_POSITIONS + sum(sizes), "crops": sum(IMAGE_CROPS[s] for s in sizes)})
    return out


def run(trace: list[dict], policy: str, max_wait_ms: float = 200.0, kernel: str = "dense") -> list[dict]:
    """Returns one row per batch: start, end, device time and the member requests."""
    queues: dict = {}
    pending = sorted(trace, key=lambda r: r["arrive_ms"])
    now, i, rows = 0.0, 0, []
    while i < len(pending) or any(queues.values()):
        while i < len(pending) and pending[i]["arrive_ms"] <= now:
            queues.setdefault(bucket_key(pending[i], policy), []).append(pending[i])
            i += 1
        ready = [k for k, q in queues.items()
                 if q and (len(q) >= BATCH or now >= q[0]["arrive_ms"] + max_wait_ms - 1e-9)]
        if not ready:
            events = [q[0]["arrive_ms"] + max_wait_ms for q in queues.values() if q]
            if i < len(pending):
                events.append(pending[i]["arrive_ms"])
            now = max(now, min(events))
            continue
        k = min(ready, key=lambda k: (queues[k][0]["arrive_ms"], k))
        batch, queues[k] = queues[k][:BATCH], queues[k][BATCH:]
        pos = [r["positions"] for r in batch]
        crops = [r["crops"] for r in batch]
        cost_pos = padded_slots(pos) if kernel == "dense" else sum(pos)
        cost_crops = padded_slots(crops) if kernel == "dense" else sum(crops)
        ms = OVERHEAD_MS + MS_PER_CROP * cost_crops + MS_PER_POSITION * cost_pos
        rows.append({"start_ms": now, "end_ms": now + ms, "device_ms": ms, "positions": pos, "crops": crops,
                     "members": [{"id": r["id"], "arrive_ms": r["arrive_ms"], "modality": r["modality"]}
                                 for r in batch]})
        now += ms
    return rows


def _quantile(values, q):
    """Nearest-rank quantile."""
    v = sorted(values)
    return v[max(0, min(len(v) - 1, int(-(-q * len(v) // 1)) - 1))]


def summarize(rows: list[dict]) -> dict:
    ttft = [r["end_ms"] - m["arrive_ms"] for r in rows for m in r["members"]]
    queue = [r["start_ms"] - m["arrive_ms"] for r in rows for m in r["members"]]
    span = max(r["end_ms"] for r in rows) - min(m["arrive_ms"] for r in rows for m in r["members"])
    return {"eta_positions": round(pooled_efficiency([r["positions"] for r in rows]), 4),
            "eta_crops": round(pooled_efficiency([r["crops"] for r in rows]), 4),
            "device_busy_ms": round(sum(r["device_ms"] for r in rows), 1),
            "queue_p50_ms": round(_quantile(queue, 0.50), 1),
            "ttft_p50_ms": round(_quantile(ttft, 0.50), 1),
            "ttft_p95_ms": round(_quantile(ttft, 0.95), 1),
            "ttft_p99_ms": round(_quantile(ttft, 0.99), 1),
            "throughput_rps": round(len(ttft) / span * 1000.0, 3),
            "mean_batch": round(len(ttft) / len(rows), 2)}
