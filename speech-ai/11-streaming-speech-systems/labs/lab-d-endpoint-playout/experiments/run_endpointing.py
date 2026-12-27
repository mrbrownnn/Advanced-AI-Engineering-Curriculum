"""Lab D experiment 1: cutoff against latency, echo, and decoder state. Synthetic audio.

    python experiments/run_endpointing.py
"""
import pathlib
import statistics as st
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from audio import conversation, onset_errors, vad_flags  # noqa: E402
from endpoint import end_latency, endpoint_times, score_turns  # noqa: E402

SEEDS, TIMEOUTS, FINAL_S = (0, 1, 2), (0.2, 0.3, 0.5, 0.8, 1.2), 0.15       # FINAL_S is an assumption
rows, curve, echo = [], {}, {}


def cell(tag, recordings, kind, timeout):
    out = []
    for seed, (x, turns) in recordings.items():
        flags, frame = vad_flags(x, kind)
        s = score_turns(endpoint_times(flags, timeout, frame), turns)
        lat = [v + FINAL_S for v in s["latencies"]]
        out.append({"experiment": tag, "vad": kind, "timeout_s": timeout, "seed": seed, "turns": len(turns),
                    "cutoff_rate": s["cutoff_rate"], "missed_rate": s["missed_rate"],
                    "latency_mean_s": st.mean(lat) if lat else None, "latency_max_s": max(lat, default=None)})
    rows.extend(out)
    known = [o["latency_mean_s"] for o in out if o["latency_mean_s"] is not None]
    return {"cutoff_rate": st.mean(o["cutoff_rate"] for o in out), "missed_rate": st.mean(o["missed_rate"] for o in out),
            "cutoff_by_seed": [o["cutoff_rate"] for o in out], "latency_mean_s": st.mean(known) if known else None,
            "budget_s": end_latency(timeout, frame, FINAL_S)}


clean = {s: conversation(s) for s in SEEDS}
print("1. Silence timeout sweep (60 turns x 3 conversations)")
for kind in ("energy", "smoothed"):
    for timeout in TIMEOUTS:
        curve[f"{kind} / T_s={timeout}"] = c = cell("timeout", clean, kind, timeout)
        print(f"   {kind:8s} T_s={timeout:.1f}: turns cut off {c['cutoff_rate']:.3f}  mean L_end {c['latency_mean_s']:.3f} s  "
              f"budget {c['budget_s']:.3f} s")

print("\n2. Break: the system's own reply leaks into the microphone (T_s = 0.5 s, reply 0.25 to 2.75 s after the turn)")
for db in (None, -30, -20, -10, 0):
    rec = {s: conversation(s, echo_db=db) for s in SEEDS}
    echo[str(db)] = c = cell(f"echo {db}", rec, "energy", 0.5)
    print(f"   echo {'none' if db is None else f'{db:+d} dB'}: mean L_end {c['latency_mean_s']:.2f} s, "
          f"missed {c['missed_rate']:.2f}, cut off {c['cutoff_rate']:.3f}")

print("\n3. Decoder state: symbol error in the first 8 symbols of a turn, and later")
state = {}
for carry in (True, False):
    pairs = [onset_errors(s, carry) for s in range(5)]
    state["carried" if carry else "reset"] = {"onset": st.mean(p[0] for p in pairs), "later": st.mean(p[1] for p in pairs)}
    rows += [{"experiment": "state", "carry": carry, "seed": s, "onset": float(p[0]), "later": float(p[1])}
             for s, p in enumerate(pairs)]
    print(f"   state {'carried' if carry else 'reset  '}: onset {st.mean(p[0] for p in pairs):.3f}, "
          f"later {st.mean(p[1] for p in pairs):.3f}")
state = {k: {a: float(b) for a, b in v.items()} for k, v in state.items()}
path = labkit.write_run(LAB, "endpointing", rows, {
    "question": "What does a shorter silence timeout buy, and what does it cost?",
    "workload": {"configuration": "60 synthetic turns x 3 seeds; log-normal pauses, median 0.25 s, sigma 0.7"},
    "aggregated_metrics": {"curve": curve, "echo": echo, "state": state},
    "known_limitations": ["the assumed pause distribution sets the cutoff curve", "tones and noise, not speech",
                          "final ASR time is an assumed constant"]})
print(f"wrote {len(rows)} rows to {path}")
