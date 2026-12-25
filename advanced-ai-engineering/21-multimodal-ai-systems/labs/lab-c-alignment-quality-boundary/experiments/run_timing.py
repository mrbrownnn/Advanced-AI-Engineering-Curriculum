"""Skew under injected timing faults, and the latency cost of window alignment (simulated).

    python experiments/run_timing.py
"""
import bisect
import json
import pathlib
import statistics
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import align  # noqa: E402
import streams  # noqa: E402

plan = json.loads((LAB / "fixtures" / "plan.json").read_text())
cases = {"clean": {}, "wrap": {"wrap": True}, "sr_offset_40ms": {"video_sr_offset_ms": 40.0},
         "rate_error_1pct": {"video_rate_error": 0.01}}
rows, summary = [], []
for name, kw in cases.items():
    s = streams.make_streams(**kw)
    for it in s["items"]:
        it["t_ref"] = align.to_reference(it["rtp"], s["sender_reports"][it["stream"]][0],
                                         s["rates"][it["stream"]])
    audio = sorted((i for i in s["items"] if i["stream"] == "audio"), key=lambda i: i["true_s"])
    times = [a["true_s"] for a in audio]
    apparent, computed = [], []
    for v in (i for i in s["items"] if i["stream"] == "video"):
        j = bisect.bisect_left(times, v["true_s"])
        a = min(audio[max(0, j - 1):j + 1], key=lambda a: abs(a["true_s"] - v["true_s"]))
        true_gap = align.skew_ms(v["true_s"], a["true_s"])
        row = {"case": name, "true_s": v["true_s"],
               "arrival_gap_ms": align.skew_ms(v["arrival_s"], a["arrival_s"]) - true_gap,
               "skew_error_ms": align.skew_ms(v["t_ref"], a["t_ref"]) - true_gap}
        rows.append(row)
        apparent.append(row["arrival_gap_ms"])
        computed.append(row["skew_error_ms"])
    reports = s["sender_reports"]["video"]
    cell = {"case": name, "median_apparent_skew_from_arrival_ms": round(statistics.median(apparent), 1),
            "max_abs_skew_error_ms": round(max(map(abs, computed)), 2),
            "video_rate_last_reports_hz": round(align.estimate_rate(reports[1], reports[2]), 1)}
    for w in plan["window_s"]:
        waits = align.window_waits(s["items"], s["origin_s"], w)
        cell[f"median_wait_ms_w{w}"] = round(1000 * statistics.median(x["wait_s"] for x in waits.values()), 1)
        cell[f"first_emit_after_start_ms_w{w}"] = round(1000 * (waits[0]["emit_s"] - s["origin_s"]), 1)
    summary.append(cell)
    print(cell)

path = labkit.write_run(LAB, "timing", rows, {
    "question": "Does reference-time mapping remove apparent skew, and which faults survive it?",
    "workload": {"cases": cases},
    "aggregated_metrics": {"cases": summary},
    "known_limitations": ["synthetic streams; uniform jitter; no loss or reordering model"],
})
print(f"wrote {len(rows)} rows to {path}")
