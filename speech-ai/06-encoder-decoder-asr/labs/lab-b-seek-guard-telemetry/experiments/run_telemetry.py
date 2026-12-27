"""Lab B experiment 1: log every seek and guard decision, then attribute the errors.

The decoder is simulated (toy_longform.Assume). The control loop and the guards are yours.

    python experiments/run_telemetry.py
"""
import pathlib
import sys
from itertools import product

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from attribution import insertion_rate_by_no_speech, recovered_words, silent_insertions, words_in  # noqa: E402
from bugged_transcribe import Options, transcribe  # noqa: E402
from guards import Thresholds  # noqa: E402
from toy_longform import apply_vad, make_recording  # noqa: E402
from wordtools import edit_distance  # noqa: E402

FILES = [make_recording(100 + i) for i in range(6)]
OFF = Thresholds(None, None, None)
rows, cells = [], {}
for beam, guards, context, onset in product((1, 5), (True, False), (True, False), (None, 0.3, 0.5, 0.7)):
    opt = Options(beam=beam, thresholds=Thresholds() if guards else OFF, condition_on_previous_text=context)
    name = f"beam {beam}, guards {'on' if guards else 'off'}, context {'on' if context else 'off'}, VAD {onset or 'off'}"
    c = dict.fromkeys(("reference_words", "errors", "silent_insertions", "short_replies", "short_lost", "windows",
                       "skipped", "words_in_skipped", "guard_fired", "guard_fired_not_skipped", "looped"), 0)
    pairs = []
    for rec in FILES:
        segments, log = transcribe(apply_vad(rec, onset) if onset else rec, opt)
        refs = [(u.start, u.end, list(u.words)) for u in rec.utterances]
        spans = [(a, b) for a, b, _ in refs]
        words = [w for *_, ws in refs for w in ws]
        short = [u for u in refs if len(u[2]) <= 2]
        c["reference_words"] += len(words)
        c["errors"] += edit_distance(words, [w for *_, ws in segments for w in ws])
        c["short_replies"] += len(short)
        c["short_lost"] += sum(recovered_words(u, segments) == 0 for u in short)
        for r in log:
            inserted = silent_insertions(r["segments"], spans)
            pairs.append((r["no_speech"], inserted))
            c["silent_insertions"] += inserted
            c["windows"] += 1
            c["skipped"] += r["skipped"]
            c["words_in_skipped"] += words_in((r["start"], r["end"]), refs) if r["skipped"] else 0
            c["guard_fired"] += r["silence_guard"]
            c["guard_fired_not_skipped"] += r["silence_guard"] and not r["skipped"]
            c["looped"] += r["ratio"] > 2.4
            if beam == 5 and guards and context:
                rows.append({"cell": name, "file": rec.seed, "silent_insertions": inserted,
                             **{k: v for k, v in r.items() if k not in ("text", "segments")}, "text": r["text"][:80]})
    c["wer"] = c["errors"] / c["reference_words"]
    c["insertions_by_no_speech"] = insertion_rate_by_no_speech(pairs, 0.6)
    cells[name] = c
    hi, lo = c["insertions_by_no_speech"]["high"], c["insertions_by_no_speech"]["low"]
    print(f"{name:46s} WER {c['wer']:.3f} silent-ins {c['silent_insertions']:4} short lost {c['short_lost']:3}/{c['short_replies']} "
          f"skipped {c['skipped']:3} (words {c['words_in_skipped']:3}) kept loops {c['looped']:2} guard {c['guard_fired']:2}"
          f"/{c['guard_fired_not_skipped']} ins/window nu>0.6: {hi[1]}/{hi[0]}={hi[2]:.2f} else {lo[1]}/{lo[0]}={lo[2]:.2f}")
path = labkit.write_run(LAB, "telemetry", rows, {
    "question": "Which window, prompt or loop decision produced each transcript error?",
    "workload": {"configuration": "6 simulated 20 min timelines, each with 60 s room tone and 30 s music"},
    "aggregated_metrics": {"cells": cells},
    "known_limitations": ["simulated decoder and VAD scores; rates are assumptions in toy_longform.Assume",
                          "raw rows only for beam 5, guards on, context on"]})
print(f"wrote {len(rows)} rows to {path}")
