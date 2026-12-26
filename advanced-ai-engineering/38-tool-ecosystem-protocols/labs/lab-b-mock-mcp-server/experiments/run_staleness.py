"""Stale reads: TTL versus subscription (CLM-058, CLM-068). All times are simulated.

Arms
  periodic : the client re-fetches every T seconds (the formula's assumption),
             under constant-rate and bursty changes. Does not use your code.
  lazy     : your cache, which fetches only when a read finds the copy expired.
  push     : your client with a subscription, with notification delay and loss.
    python experiments/run_staleness.py
    LAB_IMPL=solution python experiments/run_staleness.py
"""
import bisect
import pathlib
import random
import statistics
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

sys.path.insert(0, str(LAB / "fixtures"))
labkit.use_impl(LAB)
from client import Client  # noqa: E402
from pinning import p_stale  # noqa: E402
from server import MockServer  # noqa: E402
from wire import SimClock, Transport, bursty_changes, make_tools, poisson_changes  # noqa: E402

TTL = 300.0
RATES = {"1/day": 1 / 86400, "1/hour": 1 / 3600, "1/10min": 1 / 600}
SEEDS = range(8)


def periodic(changes, horizon, n_reads, rng):
    stale = 0
    for _ in range(n_reads):
        t = rng.uniform(0, horizon)
        fetched = t // TTL * TTL
        stale += bisect.bisect_right(changes, t) > bisect.bisect_right(changes, fetched)
    return stale / n_reads


def through_client(changes, horizon, read_gap, seed, subscribe, delay=0.0, loss=0.0):
    clock = SimClock()
    server = MockServer("https://tools.example", make_tools(3), ttl_ms=int(TTL * 1000))
    transport = Transport(server, clock, notify_delay_s=delay, notify_loss=loss, seed=10_000 + seed)
    client = Client(transport, clock)
    client.connect()
    if subscribe:
        client.subscribe()
    version = [0]

    def change():
        version[0] += 1
        server.set_tools([{**t, "description": f"revision {version[0]}"} for t in server.tools])

    for t in changes:
        clock.call_at(t, change)
    fetch_times, send = [], transport.send

    def timed_send(message, *args, **kwargs):
        if message["method"] == "tools/list":
            fetch_times.append(clock.now)
        return send(message, *args, **kwargs)

    transport.send = timed_send
    rng, t, stale, reads = random.Random(f"reads-{seed}"), 0.0, 0, 0
    while True:
        t += rng.expovariate(1 / read_gap)
        if t >= horizon:
            break
        clock.advance_to(t)
        seen = client.list_tools()
        stale += seen[0]["description"] != server.tools[0]["description"]
        reads += 1
    fetches = len(fetch_times)
    waits = [fetch_times[i] - t for t in changes for i in [bisect.bisect_left(fetch_times, t)] if i < fetches]
    return stale / reads, fetches / reads, statistics.mean(waits) if waits else None


rows = []
for label, rate in RATES.items():
    horizon = 1500 / rate
    for seed in SEEDS:
        for process, gen in (("poisson", poisson_changes), ("bursty", bursty_changes)):
            frac = periodic(gen(rate, horizon, seed), horizon, 40000, random.Random(f"reads-{seed}"))
            rows.append({"arm": "periodic", "process": process, "rate": label, "seed": seed, "stale": frac})
for label in ("1/hour", "1/10min"):
    rate = RATES[label]
    horizon = 200 / rate
    for seed in SEEDS:
        changes = poisson_changes(rate, horizon, seed)
        for gap in (30.0, 600.0):
            stale, fetch, wait = through_client(changes, horizon, gap, seed, subscribe=False)
            rows.append({"arm": "lazy", "read_gap_s": gap, "rate": label, "seed": seed, "stale": stale,
                         "fetch_per_read": fetch, "change_to_refetch_s": wait})
        for delay, loss in ((1.0, 0.0), (30.0, 0.0), (1.0, 0.2)):
            stale, fetch, wait = through_client(changes, horizon, 30.0, seed, True, delay, loss)
            rows.append({"arm": "push", "delay_s": delay, "loss": loss, "rate": label, "seed": seed,
                         "stale": stale, "fetch_per_read": fetch, "change_to_refetch_s": wait})

groups, waits = {}, {}
for r in rows:
    key = tuple((k, r[k]) for k in ("arm", "process", "read_gap_s", "delay_s", "loss", "rate") if k in r)
    groups.setdefault(key, []).append(r["stale"])
    if r.get("change_to_refetch_s") is not None:
        waits.setdefault(key, []).append(r["change_to_refetch_s"])
summary = []
for key, values in groups.items():
    mean, se = statistics.mean(values), statistics.stdev(values) / len(values) ** 0.5
    s = {**dict(key), "stale_mean": round(mean, 5), "se": round(se, 5),
         "p_stale_formula": round(p_stale(RATES[dict(key)["rate"]], TTL), 5)}
    if key in waits:
        s["change_to_refetch_s"] = round(statistics.mean(waits[key]), 1)
    summary.append(s)
    print(s)

path = labkit.write_run(LAB, "staleness", rows, {
    "question": "How often is a cached tool list stale under TTL and under subscription?",
    "workload": {"ttl_s": TTL, "seeds": list(SEEDS), "reads": "Poisson"},
    "aggregated_metrics": {"cells": summary},
    "confidence": {"method": "mean and standard error over seeds", "confidence_level": None, "intervals": {}},
    "known_limitations": ["simulation: change process, delay, and loss are assumptions, not measurements"],
})
print(f"wrote {len(rows)} rows to {path}")
