"""Lab C experiment 1: capacity, lag slope and four breaks. ALL TIMES ARE SIMULATED (load.py).

    python experiments/run_load.py
"""
import pathlib
import statistics as st
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bugged_session import Session  # noqa: E402
from capacity import diagnose, fit_slope, max_streams, predicted_slope, service_growth, stream_rtf  # noqa: E402
from load import coalescing_lag, make_jobs  # noqa: E402
from server import serve  # noqa: E402

rows = []


def summary(tag, done, **info):
    ready, lag = [d.job.ready for d in done], [d.lag for d in done]
    span = max(ready)
    out = {"experiment": tag, **info, "updates": len(done),
           "te_s": st.mean(d.job.te for d in done), "td_s": st.mean(d.job.td for d in done),
           "offered_load": sum(d.job.service for d in done) / span,
           "slope_by_arrival": fit_slope(ready, lag), "slope_by_display": fit_slope([d.finish for d in done], lag),
           "lag_p50_s": st.median(lag), "lag_p95_s": st.quantiles(lag, n=20)[-1], "lag_end_s": lag[-1],
           "service_growth": service_growth(done), "buffer_max_s": max(d.job.buffer_s for d in done),
           "batch_mean": st.mean(d.batch for d in done)}
    rows.append(out)
    for minute in range(20):                            # raw lag curve, one row per minute
        part = [d.lag for d in done if minute * 60 <= d.job.ready < (minute + 1) * 60]
        if part:
            rows.append({"experiment": tag, **info, "minute": minute, "lag_mean_s": st.mean(part)})
    return out


print("1. One stream, then the predicted capacity, then more streams until the lag grows")
sweep = {}
for C in (0.25, 0.5, 1.0, 2.0):
    one = summary("calibrate", serve(make_jobs(Session, 1, C)), chunk_s=C, streams=1)
    rtf = stream_rtf(one["te_s"], one["td_s"], C)
    n_max, measured, n = max_streams(rtf), 0, 1
    print(f"C={C:<4} t_e {one['te_s']:.3f}  t_d {one['td_s']:.3f}  RTF {rtf:.3f}  predicted N_max {n_max}")
    while True:
        s = summary("capacity", serve(make_jobs(Session, n, C)), chunk_s=C, streams=n)
        s["predicted_slope"] = predicted_slope(n * rtf)
        if s["slope_by_arrival"] <= 0.005:
            measured = n
        if n >= n_max:
            print(f"   N={n:2d} R={n * rtf:.2f}  slope {s['slope_by_arrival']:+.4f} (predicted {s['predicted_slope']:.4f}; "
                  f"against display time {s['slope_by_display']:+.4f})  lag p50 {s['lag_p50_s']:.2f} "
                  f"p95 {s['lag_p95_s']:.2f} s")
        sweep[f"C={C} / N={n}"] = s
        if n > n_max and s["slope_by_arrival"] > 0.02:
            break
        n += 1
    sweep[f"C={C} / capacity"] = {"rtf": rtf, "predicted": n_max, "largest_flat": measured}
    print(f"   largest N with a flat lag: {measured}")

print("\n2. Break: trimming off, one stream, C=1")
breaks = {}
healthy = serve(make_jobs(Session, 1, 1.0))
untrimmed = serve(make_jobs(Session, 1, 1.0, trim_s=None))
for name, done in (("trimmed", healthy), ("untrimmed", untrimmed)):
    breaks[name] = s = summary(name, done, chunk_s=1.0, streams=1)
    print(f"   {name:10s} t_d {s['td_s']:.2f} s, service growth x{s['service_growth']:.1f}, lag at the end "
          f"{s['lag_end_s']:.1f} s, diagnosis: {diagnose(done, done)}")
over = serve(make_jobs(Session, sweep["C=1.0 / capacity"]["largest_flat"] + 1, 1.0))
print(f"   one stream too many: diagnosis: {diagnose(healthy, over)}")

print("\n3. VAD gating with 60% speech, C=0.5")
for vad in (False, True):
    done = serve(make_jobs(Session, 3, 0.5, speech_share=0.6, vad=vad))
    breaks[f"vad {vad}"] = s = summary(f"vad {vad}", done, chunk_s=0.5, streams=3)
    print(f"   gate {'on ' if vad else 'off'}: offered load {s['offered_load']:.2f}, slope {s['slope_by_arrival']:+.4f}, "
          f"p95 lag {s['lag_p95_s']:.2f} s")

print("\n4. Batching, C=1")
for n in (2, 4, 8):
    for size, wait in ((1, 0.0), (8, 0.0), (8, 0.1), (8, 0.3)):
        done = serve(make_jobs(Session, n, 1.0), size, wait)
        breaks[f"batch {size} wait {wait} N={n}"] = s = summary("batch", done, chunk_s=1.0, streams=n,
                                                              batch_max=size, batch_wait_s=wait)
        print(f"   N={n} batch_max={size} wait={wait:.1f}: mean batch {s['batch_mean']:.1f}, p50 lag {s['lag_p50_s']:.2f}, "
              f"p95 {s['lag_p95_s']:.2f} s, slope {s['slope_by_arrival']:+.4f}")

print("\n5. A client that takes all waiting audio when it is late, C=0.5")
service = sweep["C=0.5 / N=1"]["te_s"] + sweep["C=0.5 / N=1"]["td_s"]
for n in (2, 4, 8):
    curve = coalescing_lag(n, 0.5, service)
    late = [lag for t, lag in curve if t > 600]
    breaks[f"coalescing N={n}"] = {"slope": fit_slope(*zip(*curve[len(curve) // 10:])), "lag_mean_s": st.mean(late)}
    rows.append({"experiment": "coalescing", "streams": n, **breaks[f"coalescing N={n}"]})
    print(f"   N={n} nominal R={n * service / 0.5:.2f}: slope {breaks[f'coalescing N={n}']['slope']:+.4f}, "
          f"mean lag {st.mean(late):.2f} s")

path = labkit.write_run(LAB, "load", rows, {
    "question": "Does RTF predict capacity and lag slope, and how does a leak differ from saturation?",
    "workload": {"configuration": "one simulated device, 20 minutes per cell, costs in load.py"},
    "aggregated_metrics": {"sweep": sweep, "breaks": breaks},
    "known_limitations": ["all times are simulated", "one seed per cell", "no network, no memory limit"]})
print(f"wrote {len(rows)} rows to {path}")
