"""Lab B experiment 1: what debounce settings do to the pauses you measure and to cut-offs.

    python experiments/run_debounce.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from debounce import VadParams, pauses, segments  # noqa: E402
from endpointing import effective_tau, predicted_cut_rate, run_endpointer, survival  # noqa: E402
from traffic import POPULATIONS, WINDOW_MS, make_traffic  # noqa: E402

N = 400
SETTINGS = {"default 0.2/0.2": VadParams(), "stop 0.1": VadParams(stop_secs=0.1),
            "stop 0.4": VadParams(stop_secs=0.4), "start 0.1": VadParams(start_secs=0.1),
            "start 0.4": VadParams(start_secs=0.4), "confidence 0.5": VadParams(confidence=0.5),
            "confidence 0.8": VadParams(confidence=0.8)}
rows, out = [], {}
print("delay after the VAD stop is 500 ms everywhere")
for name, population in POPULATIONS.items():
    turns = make_traffic(population, N, seed=2)
    truth = [b[0] - a[1] for t in turns for a, b in zip(t.spoken, t.spoken[1:])]
    for label, p in SETTINGS.items():
        data = [(t, segments(t.windows, p)) for t in turns]
        missed = sum(not s for _, s in data)
        data = [(t, s) for t, s in data if s]
        seen, counts = [x for _, s in data for x in pauses(s)], [len(s) - 1 for _, s in data]
        outcomes = [run_endpointer(s, [500] * len(s), t.end_ms) for t, s in data]
        t_eot = [o.t_eot for o in outcomes if o.t_eot is not None]
        cell = {"true_pauses": len(truth), "seen_pauses": len(seen), "turns_not_detected": missed,
                "survival_seen": {tau: survival(seen, tau) for tau in (200, 300, 500, 800, 1200)},
                "survival_true": {tau: survival(truth, tau) for tau in (200, 300, 500, 800, 1200)},
                "cut_measured": float(np.mean([o.cut for o in outcomes])),
                "cut_predicted": predicted_cut_rate(seen, counts, effective_tau(500, p)),
                "cut_predicted_with_t_eot_as_tau": predicted_cut_rate(
                    seen, counts, 500 + p.stop_windows * WINDOW_MS),
                "t_eot_median": float(np.median(t_eot)), "t_eot_p95": float(np.percentile(t_eot, 95))}
        out[f"{name} / {label}"] = cell
        rows += [{"population": name, "vad": label, "turn": t.turn_id, "pauses": pauses(s),
                  "alarms": o.false_alarms} for (t, s), o in zip(data, outcomes)]
        print(f"{name:16s} {label:16s} pauses true/seen {len(truth):4d}/{len(seen):4d}  not detected {missed:3d}  "
              f"P_cut measured {cell['cut_measured']:.3f} predicted {cell['cut_predicted']:.3f} "
              f"(with tau = t_eot {cell['cut_predicted_with_t_eot_as_tau']:.3f})  "
              f"t_eot median {cell['t_eot_median']:.0f} p95 {cell['t_eot_p95']:.0f}")

# A short answer such as "no": how often does it enter SPEAKING at all?
rng, words = np.random.default_rng(3), {}
for label, dips in (("clean", 0.0), ("telephony", POPULATIONS["telephony 8 kHz"].dip_rate)):
    for start in (0.1, 0.2, 0.4):
        for ms in (150, 250, 400):
            k = int(np.ceil(ms / WINDOW_MS))
            hits = 0
            for _ in range(300):
                conf = np.where(rng.random(k) < dips, 0.4, 0.9)
                hits += bool(segments([(c, 0.8) for c in conf] + [(0.1, 0.2)] * 20, VadParams(start_secs=start)))
            words[f"{label} / start {start} / {ms} ms word"] = hits / 300
print("short word enters SPEAKING:", {k: round(v, 2) for k, v in words.items()})
path = labkit.write_run(LAB, "debounce", rows, {
    "question": "Which pauses does a VAD setting show, and does the independence formula predict cut-offs?",
    "workload": {"configuration": f"{N} synthetic turns per population, {len(SETTINGS)} VAD settings, delay 500 ms"},
    "aggregated_metrics": {"cells": out, "short_words": words},
    "known_limitations": ["synthetic confidence and volume streams", "pause distributions are assumed"]})
print(f"wrote {len(rows)} rows to {path}")
