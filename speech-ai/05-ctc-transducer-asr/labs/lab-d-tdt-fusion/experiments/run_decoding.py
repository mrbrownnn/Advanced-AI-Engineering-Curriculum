"""Lab D experiment 1: RNN-T against TDT greedy decoding on one encoder, and four breaks.

Joint calls are exact counts. Times are real NumPy times on your CPU for a toy; they are not
NeMo times. "WER" is the token error rate of the toy.

    python experiments/run_decoding.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from greedy import batched_calls, rnnt_calls, rnnt_greedy, tdt_greedy, tdt_min_calls, tokens_of  # noqa: E402
from metrics import error_rates, wer_interval  # noqa: E402
from tdt_toy import BLANK, DURATIONS, FRAME_S, SLICES, VOCAB, Domains, Toy, dataset  # noqa: E402

N = 100
toy, text = Toy(), Domains()
rows, table, traces, durations_used = [], {}, {}, {}


def decode(head, enc):
    joint = toy.joint(head, enc)
    return rnnt_greedy(joint, len(enc), VOCAB) if head == "rnnt" else tdt_greedy(joint, len(enc), VOCAB, DURATIONS)


def evaluate(name, data, head):
    pairs, frames, tokens, calls, dec_s, steps_all = [], 0, 0, 0, 0.0, []
    for y, x, _ in data:
        enc = toy.encode(x)
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            steps = decode(head, enc)
            best = min(best, time.perf_counter() - start)
        dec_s += best
        hyp = tokens_of(steps, VOCAB)
        pairs.append((y, hyp))
        steps_all.append(steps)
        frames, tokens, calls = frames + len(x), tokens + len(hyp), calls + len(steps)
        rows.append({"set": name, "head": head, "T": len(x), "U_ref": len(y), "U_hyp": len(hyp), "calls": len(steps), "ref": y, "hyp": hyp})
    traces[name, head] = steps_all
    return {**error_rates(pairs), "ci95": wer_interval(pairs), "T": frames, "U": tokens, "calls": calls, "decoder_s": dec_s,
            "mean_advance": float(np.mean([s.advance for t in steps_all for s in t]))}


sets = {s: dataset(N, 200 + i, text.source, s) for i, s in enumerate(SLICES)}
sets["repeated token"] = dataset(N, 210, lambda rng: [int(rng.integers(VOCAB))] * int(rng.integers(6, 14)))
for name, data in sets.items():
    a, b = evaluate(name, data, "rnnt"), evaluate(name, data, "tdt")
    enc_s = 0.0
    for _, x, _ in data:
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            toy.encode(x)
            best = min(best, time.perf_counter() - start)
        enc_s += best
    audio_s = a["T"] * FRAME_S
    speed = {k: (k * enc_s + a["decoder_s"]) / (k * enc_s + b["decoder_s"]) for k in (1, 10, 100)}
    table[name] = {"rnnt": a, "tdt": b, "encoder_s": enc_s, "call_ratio": a["calls"] / b["calls"],
                   "decoder_time_ratio": a["decoder_s"] / b["decoder_s"], "end_to_end_by_encoder_size": speed,
                   "bound": rnnt_calls(a["T"], a["U"]) / tdt_min_calls(a["T"], a["U"], max(DURATIONS)),
                   "rtfx": {h: audio_s / (enc_s + r["decoder_s"]) for h, r in (("rnnt", a), ("tdt", b))}}
    r = table[name]
    print(f"{name:15s} T/U(hyp) {a['T'] / a['U']:5.2f}  WER rnnt {a['wer']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] D {a['del']:.3f} "
          f"tdt {b['wer']:.3f} [{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}] D {b['del']:.3f}\n    calls {a['calls']} / {b['calls']} = {r['call_ratio']:.2f}, "
          f"mean TDT advance {b['mean_advance']:.2f}, bound {r['bound']:.2f}, decoder time ratio {r['decoder_time_ratio']:.2f}, RTFx {r['rtfx']['rnnt']:.0f} / {r['rtfx']['tdt']:.0f}, "
          "end to end with encoder x1, x10, x100: " + ", ".join(f"{v:.2f}" for v in speed.values()))

# Batching: replay the traces of utterances with very different T, U and pauses.
batch = {}
mixed = [t for s in SLICES for t in traces[s, "tdt"][:32]]
mixed_rnnt = [t for s in SLICES for t in traces[s, "rnnt"][:32]]
order = np.random.default_rng(0).permutation(len(mixed))
for size in (1, 4, 16, 32):
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    base = sum(batched_calls([mixed_rnnt[i] for i in g], "independent") for g in groups)
    lock_base = sum(batched_calls([mixed_rnnt[i] for i in g], "lockstep") for g in groups)
    tdt = {r: sum(batched_calls([mixed[i] for i in g], r) for g in groups) for r in ("independent", "lockstep")}
    batch[size] = {"rnnt_independent": base, "rnnt_lockstep": lock_base, **tdt}
    print(f"batch {size:2d}: batched calls, own clock: rnnt {base}, tdt {tdt['independent']} ({base / tdt['independent']:.2f}x); "
          f"shared clock: rnnt {lock_base}, tdt {tdt['lockstep']} ({lock_base / tdt['lockstep']:.2f}x)")

# BREAK: the TDT joint (26 wide) in an RNN-T path (21 wide), three ways.
wrong = {}
data = sets["normal"]


def adapters(enc):
    j = toy.joint("tdt", enc)
    keep_all = [*range(BLANK), *range(BLANK + 1, BLANK + 1 + len(DURATIONS)), BLANK]
    return {"no adapter": (j, VOCAB), "first 21 logits (durations ignored)": (lambda t, o: j(t, o)[:VOCAB + 1], VOCAB),
            "last 21 logits, last one is blank": (lambda t, o: j(t, [k for k in o if k < VOCAB])[-(VOCAB + 1):], VOCAB),
            "all 26 logits, durations read as tokens": (lambda t, o: j(t, [k for k in o if k < VOCAB])[keep_all], VOCAB + len(DURATIONS))}


for name in adapters(toy.encode(data[0][1])):
    try:
        pairs = []
        for y, x, _ in data:
            joint, v = adapters(toy.encode(x))[name]
            pairs.append((y, tokens_of(rnnt_greedy(joint, len(x), v), v)))
        wrong[name] = error_rates(pairs)
        print(f"TDT joint in an RNN-T decoder, {name}: WER {wrong[name]['wer']:.2f}")
    except ValueError as e:
        wrong[name] = {"error": str(e)}
        print(f"TDT joint in an RNN-T decoder, {name}: ValueError: {e}")
print("wrote", labkit.write_run(LAB, "decoding", rows, {
    "question": "How much faster is TDT greedy decoding, in calls and in time?",
    "workload": {"configuration": f"toy transducer, {N} synthetic utterances per set, batch 1 for times"},
    "aggregated_metrics": {"sets": table, "batched_calls": batch, "wrong_head": wrong},
    "confidence": {"method": "bootstrap over utterances (WER only)", "confidence_level": 0.95, "intervals": "ci95 fields"},
    "known_limitations": ["NumPy times of a toy, best of 3 per utterance", "a larger encoder is simulated by multiplying measured encoder time",
                          "shared clock is a replay model, not a batched decoder", "heads trained on known alignments"]}))
