"""Lab B experiment 2: quality against device time, and what P50 and P99 do under load.

Quality comes from toy models that were really run. ALL TIMES ARE SIMULATED from device.py.

    python experiments/run_frontier.py
"""
from common import GENERATED, LAB, features, labkit, real_images, right_shape
import numpy as np
from device import Accelerator, Times, poisson_arrivals, service_times
from quality import fid
from serving import fifo_latency, frontier, gain_at, image_ms, time_stages

N, T = 2000, Times()
CONFIGS = {"full-28-cfg": (28, True), "full-28": (28, False), "full-8-cfg": (8, True), "full-4-cfg": (4, True),
           "distilled-4": (4, False)}
real = features(real_images(N, 7))
rows, table, load_table = [], {}, {}
for name, (steps, cfg) in CONFIGS.items():
    x = GENERATED[name][:N]
    table[name] = {"ms_b1": image_ms(T, steps, cfg=cfg), "ms_b4": image_ms(T, steps, cfg=cfg, b=4),
                   "fid": fid(x, real), "right_shape": right_shape(x)}
for b in (1, 4):
    best = frontier({k: (v[f"ms_b{b}"], v["fid"]) for k, v in table.items()})
    print(f"frontier at batch {b}: {best}")
    for k in table:
        table[k][f"on_frontier_b{b}"] = k in best
for name, r in table.items():
    print(f"  {name:12s} {r['ms_b1']:6.0f} ms at b=1  {r['ms_b4']:6.0f} ms/image at b=4  FID(n={N}) {r['fid']:.4f}  "
          f"right shape {r['right_shape']:.3f}")

# Stage timing, with and without synchronization.
stages = {"text": T.text(1), "denoiser": 4 * T.denoiser(1), "vae": T.vae(1)}
good = {k: float(np.mean(v)) for k, v in time_stages(Accelerator(stages), list(stages), repeats=5, warmup=1).items()}
device, bad = Accelerator(stages), {}
for s in stages:
    start = device.now()
    device.launch(s)
    if s == "vae":
        device.sync()
    bad[s] = device.now() - start
print("stage ms, synchronized and warm:       ", {k: round(v, 1) for k, v in good.items()})
print("stage ms, one sync at the end, cold run:", {k: round(v, 1) for k, v in bad.items()})

# Latency quantiles. Each request adds a 25 ms safety check, and 2% of them a 400 ms retry.
full, fast = table["full-28-cfg"]["ms_b1"], table["distilled-4"]["ms_b1"]
COUNT = 20000
for retry in (0.0, 0.02):
    def draw(ms, seed):
        return service_times(ms, COUNT, np.random.default_rng(seed), retry_share=retry)
    mean = {ms: ms + 25 + 400 * retry for ms in (full, fast)}
    util = 0.7
    scenarios = {"no queue": (None, None), "same arrival rate": (util / mean[full], util / mean[full]),
                 "same utilization": (util / mean[full], util / mean[fast])}
    for name, rates in scenarios.items():
        lat = []
        for ms, rate in zip((full, fast), rates):
            service = draw(ms, 1)
            lat.append(service if rate is None else
                       fifo_latency(poisson_arrivals(1000 * rate, COUNT, np.random.default_rng(2)), service))
        key = f"{name}, {retry:.0%} retries"
        load_table[key] = {"gain_p50": gain_at(*lat, 0.5), "gain_p99": gain_at(*lat, 0.99),
                           "full_p50_p99": [float(np.quantile(lat[0], q)) for q in (0.5, 0.99)],
                           "distilled_p50_p99": [float(np.quantile(lat[1], q)) for q in (0.5, 0.99)]}
        r = load_table[key]
        rows.append({"scenario": key, **r})
        print(f"{key:32s} gain P50 {r['gain_p50']:5.1f}x  P99 {r['gain_p99']:5.1f}x   full {r['full_p50_p99'][0]:6.0f} / "
              f"{r['full_p50_p99'][1]:6.0f} ms   distilled {r['distilled_p50_p99'][0]:5.0f} / {r['distilled_p50_p99'][1]:5.0f} ms")

path = labkit.write_run(LAB, "frontier", rows + [{"config": k, **v} for k, v in table.items()], {
    "question": "Which configurations are on the frontier, and is the latency gain smaller at P99 than at P50?",
    "workload": {"configuration": f"toy models at n={N}; simulated stage times; {COUNT} simulated requests per scenario"},
    "aggregated_metrics": {"configs": table, "stages_synchronized": good, "stages_unsynchronized": bad, "load": load_table},
    "known_limitations": ["all times are simulated from device.py", "one device, one request at a time, no batching in the queue",
                          "retry share and duration are assumptions, and they decide the P99 without a queue"]})
print(f"wrote {len(rows) + len(table)} rows to {path}")
