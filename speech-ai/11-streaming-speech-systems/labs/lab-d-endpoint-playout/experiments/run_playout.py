"""Lab D experiment 2: text wait, playout delay, and what a reorder buffer does. SIMULATED links.

    python experiments/run_playout.py
"""
import pathlib
import statistics as st
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from network import REPLIES, packets, tts_stream  # noqa: E402
from playout import arrival_bound, constant_rate_bound, play, ttfa, words_before_start  # noqa: E402
from reorder import AdaptiveTarget, ReorderBuffer  # noqa: E402

T0, DELAY, HOLD, PERIOD = 0.15, 0.05, 0.10, 0.02
rows, text, playout, hold = [], {}, {}, {}

print("1. Time to first audio: wait for a sentence, or stream with 2 words of lookahead")
for rate in (4, 8, 16):
    for mode in ("sentence", "stream"):
        values = [ttfa(words_before_start(r, mode), rate, T0, DELAY, HOLD) for r in REPLIES]
        text[f"{mode} / {rate} words per s"] = {"mean_s": st.mean(values), "max_s": max(values)}
        rows += [{"experiment": "ttfa", "mode": mode, "rate": rate, "reply": i, "ttfa_s": v} for i, v in enumerate(values)]
        print(f"   {rate:2d} words/s {mode:8s}: mean {st.mean(values):.2f} s, max {max(values):.2f} s")

print("\n2. Playout delay, 200 utterances of 2 to 10 s per cell. Two ways to choose B:")
print("   formula: constant-rate bound with J = 3 x mean jitter; measured: 95% quantile of the bound on 200 OTHER utterances")
CASES = {"steady": {}, "jitter 30 ms": {"jitter_s": 0.03}, "200 ms bursts": {"jitter_s": 0.01, "burst": 0.05},
         "tcp, 2% loss": {"jitter_s": 0.01, "loss": 0.02, "link": "tcp"},
         "udp, 2% loss": {"jitter_s": 0.01, "loss": 0.02}, "slow tts, rho 1.2": {"rho": 1.2, "jitter_s": 0.01}}
for n, (name, kw) in enumerate(CASES.items()):
    rng = np.random.default_rng(100 + n)
    lengths = rng.uniform(2, 10, 400)
    all_ = [tts_stream(rng, float(u), t0=T0, delay_s=DELAY, **kw) for u in lengths]
    learn, held, held_u = all_[:200], all_[200:], lengths[200:]
    measured = float(np.quantile([arrival_bound(c) for c in learn], 0.95))
    formula = [constant_rate_bound(T0 + DELAY, kw.get("rho", 0.5), float(u), 3 * kw.get("jitter_s", 0.0)) for u in held_u]
    playout[name] = {}
    for label, delays in (("formula", formula), ("measured", [measured] * 200),
                          ("own bound", [arrival_bound(c) for c in held])):
        runs = [play(c, b) for c, b in zip(held, delays)]
        rows += [{"experiment": "playout", "case": name, "rule": label, "utterance_s": float(u), "B_s": float(b), **p}
                 for u, b, p in zip(held_u, delays, runs)]
        playout[name][label] = r = {"mean_B_s": float(np.mean(delays)), "with_gap": st.mean(p["underruns"] > 0 for p in runs),
                                    "gap_ms": 1000 * st.mean(p["gap_s"] for p in runs),
                                    "lost_chunks": st.mean(p["lost"] for p in runs)}
        print(f"   {name:18s} {label:9s}: mean B {r['mean_B_s']:.2f} s, utterances with a gap {r['with_gap']:.3f}, "
              f"mean gap {r['gap_ms']:.0f} ms, lost chunks {r['lost_chunks']:.2f}")

print("\n3. Reorder buffer (16 packets, prefetch 4) and an adaptive target, 3000 packets of 20 ms")
for jitter in (0.0, 0.005, 0.01, 0.02, 0.04, 0.08):
    stream = packets(np.random.default_rng(7), 3000, jitter)
    buffer, target, sent, waits, behind, targets = ReorderBuffer(16, 4), AdaptiveTarget(), {}, [], [], []
    released = 0
    for at, seq in stream:
        sent[seq] = at
        for f in buffer.add(seq):
            waits.append(at - sent[f])
            behind.append(sum(s in sent for s in range(f + 1, f + 17)))
            released += 1
        targets.append(target.update(at, seq * PERIOD))
    hold[f"{1000 * jitter:.0f} ms"] = h = {
        "wait_mean_ms": 1000 * st.mean(waits), "wait_p95_ms": 1000 * float(np.quantile(waits, 0.95)),
        "newer_packets_at_release": st.mean(behind), "never_released": 3000 - released,
        "adaptive_target_ms": 1000 * st.mean(targets[500:])}
    rows.append({"experiment": "hold", "jitter_s": jitter, **h})
    print(f"   mean jitter {1000 * jitter:2.0f} ms: wait {h['wait_mean_ms']:.0f} ms (p95 {h['wait_p95_ms']:.0f}), newer packets at "
          f"release {h['newer_packets_at_release']:.1f}, not released {h['never_released']}, "
          f"adaptive target {h['adaptive_target_ms']:.0f} ms")

print("\n4. Break: packet 30 never arrives (no jitter)")
buffer, release = ReorderBuffer(16, 4), {}
for at, seq in packets(np.random.default_rng(0), 80, 0.0, drop=(30,)):
    for f in buffer.add(seq):
        release[f] = at
        rows.append({"experiment": "drop", "frame": f, "released_at_s": at, "wait_s": at - (f * PERIOD + DELAY)})
for f in (25, 26, 28, 29, 30, 31, 32, 41, 42, 60):
    wait = f"{1000 * (release[f] - f * PERIOD - DELAY):.0f} ms after it arrived" if f in release else "NEVER"
    print(f"   frame {f}: released {wait}")
path = labkit.write_run(LAB, "playout", rows, {
    "question": "How large must a playout delay be, and which component provides it?",
    "workload": {"configuration": "simulated TTS and links, see network.py"},
    "aggregated_metrics": {"ttfa": text, "playout": playout, "hold": hold,
                           "drop_longest_wait_s": max(release[f] - f * PERIOD - DELAY for f in release)},
    "known_limitations": ["simulated link, one packet per frame", "the adaptive target is a simplified stand-in"]})
print(f"wrote {len(rows)} rows to {path}")
