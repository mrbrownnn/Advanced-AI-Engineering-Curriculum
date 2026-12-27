"""Lab D: which level carries the phone, which carries the speaker, and what resynthesis keeps.

Simulation: toy codecs on synthetic vowels. "Speakers" are parameter sets.

    python experiments/run_probe.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-vq-rvq-fsq")
from probe import (cosine, fit_probe, histograms, one_hot, paired_interval, predict, shuffled,  # noqa: E402
                   split_groups)
from semantic_codecs import ToySemanticCodec  # noqa: E402
from synth import PHONES, corpus, speakers  # noqa: E402

SIZE, LEVELS, VOICES, KINDS = 64, 4, 16, ("acoustic", "distilled", "split")
codec_data = corpus("clean", 64, seed=1, voices=speakers(16, seed=100))    # fits the codecs
data = corpus("clean", 8 * VOICES, seed=2, voices=speakers(VOICES, seed=200))    # probes: new speakers
phones = np.concatenate([u.phones for u in data])
speaker = np.concatenate([np.full(len(u.phones), u.speaker) for u in data])
utterance = np.concatenate([np.full(len(u.phones), u.uid) for u in data])
mel = np.concatenate([u.mel for u in data])
rng = np.random.default_rng(0)
new_speaker = split_groups(speaker, 0.25, rng)                         # phone probe: unseen speakers
new_utterance = np.isin(utterance, [u.uid for u in data if u.uid // VOICES >= 6])    # speaker probe: unseen utterances


def phone_hits(features, test=new_speaker):
    w = fit_probe(features[~test], phones[~test], len(PHONES))
    return predict(w, features[test]) == phones[test]


def speaker_hits(codes):
    ids, x = histograms(codes, utterance, SIZE)
    test, who = ids // VOICES >= 6, ids % VOICES
    return predict(fit_probe(x[~test], who[~test], VOICES, ridge=0.1), x[test]) == who[test]


# A recogniser and a speaker embedding for resynthesis, both fitted to original mel frames.
recogniser = fit_probe(mel[~new_speaker], phones[~new_speaker], len(PHONES))
centre = mel.mean(0)
print(f"recogniser on original mel, unseen speakers: {np.mean(predict(recogniser, mel[new_speaker]) == phones[new_speaker]):.3f}")

rows, summary, hits, codes = [], {}, {}, {}
for kind in KINDS:
    codec = ToySemanticCodec(kind, [u.mel for u in codec_data], SIZE, LEVELS)
    codes[kind] = np.concatenate([codec.encode(u.mel) for u in data])
    for q in range(LEVELS):
        one = codes[kind][:, q:q + 1]
        hits[kind, q] = phone_hits(one_hot(one, SIZE))
        rows.append({"codec": kind, "level": q + 1, "phone_accuracy": float(hits[kind, q].mean()),
                     "speaker_accuracy": float(speaker_hits(one).mean()),
                     "phone_accuracy_shuffled": float(phone_hits(one_hot(shuffled(one, rng), SIZE)).mean())})
        r = rows[-1]
        print(f"{kind:9s} level {q + 1}: phone {r['phone_accuracy']:.3f} (shuffled {r['phone_accuracy_shuffled']:.3f})  "
              f"speaker {r['speaker_accuracy']:.3f} (chance {1 / VOICES:.3f})")
    for n in (1, 2, 4):
        out = codec.decode(codes[kind], n)
        keep = [cosine(out[utterance == u.uid].mean(0) - centre, u.mel.mean(0) - centre) for u in data]
        rows.append({"codec": kind, "levels_used": n, "speaker_cosine": float(np.mean(keep)),
                     "phone_error": float(np.mean(predict(recogniser, out[new_speaker]) != phones[new_speaker])),
                     "rmse_db": float(np.sqrt(np.mean((out - mel) ** 2)))})
        r = rows[-1]
        print(f"{kind:9s} decoded from {n} level(s): phone error {r['phone_error']:.3f}  "
              f"speaker cosine {r['speaker_cosine']:.3f}  RMSE {r['rmse_db']:.2f} dB")

groups = speaker[new_speaker]
pairs = {f"{k}: level 1 minus level {q + 1}": ((k, 0), (k, q)) for k in KINDS for q in (1, 2, 3)}
pairs |= {f"level 1: {k} minus acoustic": ((k, 0), ("acoustic", 0)) for k in ("distilled", "split")}
intervals = {}
for name, (a, b) in pairs.items():
    by_speaker = paired_interval(hits[a], hits[b], groups, rng)
    by_frame = paired_interval(hits[a], hits[b], np.arange(len(groups)), rng, draws=200)
    intervals[name] = {"by_speaker": by_speaker, "by_frame": by_frame}
    print(f"{name:36s} {by_speaker[0]:+.3f}  by speaker [{by_speaker[1]:+.3f}, {by_speaker[2]:+.3f}]  "
          f"by frame [{by_frame[1]:+.3f}, {by_frame[2]:+.3f}]")

# The same probe with a random split of frames: test frames then have near copies in training.
leak = {}
for name, test in (("unseen speakers", new_speaker), ("random frames", rng.random(len(phones)) < 0.25)):
    leak[name] = float(phone_hits(one_hot(codes["acoustic"], SIZE), test).mean())
print("acoustic, all levels, phone accuracy by split:", {k: round(v, 3) for k, v in leak.items()})
path = labkit.write_run(LAB, "probe", rows, {
    "question": "Is level 1 more phonetic than later levels, and where is the speaker?",
    "workload": {"configuration": f"K={SIZE}, Q={LEVELS}, {VOICES} synthetic speakers, {len(data)} utterances of 2 s"},
    "aggregated_metrics": {"paired_differences": intervals, "split_effect": leak},
    "confidence": {"method": "paired bootstrap over held-out speakers", "confidence_level": 0.95, "intervals": "paired_differences"},
    "known_limitations": ["toy codecs and a label-free simulated teacher; not SpeechTokenizer, Mimi or EnCodec",
                          "phone error of a linear recogniser stands in for WER; mean-mel cosine for a speaker embedding",
                          "four held-out speakers: intervals by speaker are rough"]})
print(f"wrote {len(rows)} rows to {path}")
