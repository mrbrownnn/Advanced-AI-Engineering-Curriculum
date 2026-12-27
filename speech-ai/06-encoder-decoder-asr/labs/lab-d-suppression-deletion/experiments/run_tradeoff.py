"""Lab D: score mitigations on HR and DR together, then hide part of the test set.

Synthetic audio and a toy recognizer. The rates describe the toy, not Whisper.

    python experiments/run_tradeoff.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402
from mitigations import bag_filter, build_bag, drop_isolated, vad_spans  # noqa: E402
from rates import break_even_cost, deletion_rate, emission_rate, paired_trade, wilson  # noqa: E402
from toy_recognizer import (NULL, SR, Recognizer, level_db, make_long, make_non_speech, make_speech,  # noqa: E402
                            text_of)
from wordtools import edit_distance  # noqa: E402

asr = Recognizer()
N, S, LONG = make_non_speech(50, seed=1), make_speech(70, seed=2), make_long(20, seed=3)
bag = build_bag([text_of(asr(c.audio)) for c in make_non_speech(50, seed=11)])       # separate build clips


def vad(audio, onset, null=NULL):
    keep = np.zeros(len(audio), bool)
    for a, b in vad_spans(level_db(audio), onset):
        keep[round(a * SR): round(b * SR)] = True
    return text_of(asr(np.where(keep, audio, 0.0), null)) if keep.any() else ""


METHODS = {"baseline": lambda x: text_of(asr(x)),
           "energy VAD -40 dB": lambda x: vad(x, -40), "energy VAD -28 dB": lambda x: vad(x, -28),
           "silence threshold 0.5 s": lambda x: text_of(drop_isolated(asr(x), len(x) / SR, 0.5, 0.75)),
           "phrase bag": lambda x: bag_filter(text_of(asr(x)), bag)}
for delta in (0.04, 0.08, 0.16, 0.24):
    METHODS[f"null score +{delta:.2f}"] = lambda x, d=delta: text_of(asr(x, NULL + d))
METHODS["VAD -40 dB, null +0.08"] = lambda x: vad(x, -40, NULL + 0.08)

refs, rows, table, trades, out = [c.reference for c in S], [], {}, {}, {}
for name, method in METHODS.items():
    tn, ts, tl = ([method(c.audio) for c in clips] for clips in (N, S, LONG))
    out[name] = (tn, ts)
    rows += [{"method": name, "set": label, "kind": c.kind, "reference": c.reference, "text": t}
             for label, clips, texts in (("N", N, tn), ("S", S, ts), ("long", LONG, tl)) for c, t in zip(clips, texts)]
    hr, dr = emission_rate(tn), deletion_rate(refs, ts)
    by_n = {k: emission_rate([t for c, t in zip(N, tn) if c.kind == k]) for k in dict.fromkeys(c.kind for c in N)}
    by_s = {k: deletion_rate([c.reference for c in S if c.kind == k], [t for c, t in zip(S, ts) if c.kind == k])
            for k in dict.fromkeys(c.kind for c in S)}
    trades[name] = tr = paired_trade(out["baseline"][0], tn, refs, out["baseline"][1], ts)
    wer = sum(edit_distance(c.reference.split(), t.split()) for c, t in zip(LONG, tl)) / \
        sum(len(c.reference.split()) for c in LONG)
    table[name] = {"HR": [hr.count, hr.total, *wilson(hr)], "DR": [dr.count, dr.total, *wilson(dr)],
                   "HR_by_type": {k: [r.count, r.total] for k, r in by_n.items()},
                   "DR_by_kind": {k: [r.count, r.total] for k, r in by_s.items()},
                   "trade": [tr.fixed, tr.broken, tr.lost, tr.gained], "wer_long": wer,
                   "halves_HR": hr.value < emission_rate(out["baseline"][0]).value / 2}
    print(f"{name:24s} HR {hr.count:3}/{hr.total}={hr.value:.2f} { {k: r.count for k, r in by_n.items()} }  "
          f"DR {dr.count:3}/{dr.total}={dr.value:.3f} { {k: r.count for k, r in by_s.items()} }  "
          f"fixed/broken/lost/gained {tr.fixed}/{tr.broken}/{tr.lost}/{tr.gained}  WER long {wer:.3f}")

counts = {t: out["baseline"][0].count(t) for t in set(out["baseline"][0]) if t}
top = [[n, t, refs.count(t)] for t, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:10]]
print("bag:", bag, "\ntop outputs on N (count, text, times it is a true reference in S):", top)
names = [n for n in METHODS if n != "baseline"]
costs = {f"{a} vs {b}": break_even_cost(trades[a], trades[b]) for i, a in enumerate(names) for b in names[i + 1:]}
print("break-even cost of one lost utterance:", {k: round(v, 2) for k, v in costs.items() if v is not None})

hidden = {}
for label, drop in (("no thank-you / bye references", lambda c: c.reference.split()[0] in ("thank", "bye")),
                    ("no quiet clips", lambda c: c.kind == "quiet")):
    keep = [i for i, c in enumerate(S) if not drop(c)]
    hidden[label] = {m: [deletion_rate([refs[i] for i in keep], [ts[i] for i in keep]).count, len(keep)]
                     for m, (_, ts) in out.items()}
    print(f"DR, {label}: {hidden[label]}")
path = labkit.write_run(LAB, "tradeoff", rows, {
    "question": "Does any mitigation halve HR without deleting short, repeated or quiet speech?",
    "workload": {"configuration": f"{len(N)} non-speech clips, {len(S)} short utterances, {len(LONG)} long ones"},
    "aggregated_metrics": {"methods": table, "bag": bag, "top_phrases": top, "break_even_cost": costs,
                           "test_set_with_a_hole": hidden},
    "confidence": {"method": "Wilson interval per rate", "confidence_level": 0.95, "intervals": "inside methods"},
    "known_limitations": ["toy recognizer; priors and null score are invented", "energy VAD, not a trained one",
                          "drop_isolated is a toy rule, not the timing.py anomaly score"]})
print(f"wrote {len(rows)} rows to {path}")
