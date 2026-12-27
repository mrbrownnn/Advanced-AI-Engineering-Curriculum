"""Lab C experiment: SIM and round-trip WER under prompt control. Synthetic speakers, toy models.

    python experiments/run_prompt_grid.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from evaluate import corpus_wer, cosine, edit_distance, paired_interval, segment_similarity  # noqa: E402
from toy_world import (FPS, SYSTEMS, WORD_FRAMES, Recogniser, SpeakerModel, channel, make_speaker,  # noqa: E402
                       random_words, record, words_for)

SPEAKERS, UTTERANCES, TEXT_S = 24, 3, 12
CELLS = [(s, "clean", "correct") for s in (3, 6, 10, 15)] + [
    (10, "noisy", "correct"), (10, "reverberant", "correct"), (3, "clean", "wrong"), (10, "clean", "wrong"),
    (3, "clean", "absent"), (10, "clean", "absent")]
SV = {"SV-1": SpeakerModel("SV-1", "mean", 8, 0), "SV-2": SpeakerModel("SV-2", "mean+std", 12, 1)}
asr = Recogniser()

rows = []
for spk in range(SPEAKERS):
    speaker = make_speaker(spk)
    for utt in range(UTTERANCES):
        rng = np.random.default_rng((7, spk, utt))
        # All cells of one utterance share speaker, text, enrolment and the start of the prompt.
        text, words = random_words(words_for(TEXT_S), rng), random_words(words_for(15), rng)
        full_prompt = record(speaker, words, rng)
        enrolment = record(speaker, random_words(words_for(15), rng), rng)
        truth = record(speaker, text, rng)
        other_words = random_words(len(words), rng)
        for seconds, condition, transcript in CELLS:
            n = words_for(seconds)
            prompt = channel(full_prompt[:seconds * FPS], condition)
            given = {"correct": words[:n], "wrong": other_words[:n], "absent": None}[transcript]
            outputs = {"ground truth": truth}
            for name, system in SYSTEMS.items():
                outputs[name] = system.speak(prompt, given, text, np.random.default_rng((8, spk, utt)))
            for name, x in outputs.items():
                row = {"speaker": spk, "utterance": utt, "system": name, "cell": f"{seconds} s, {condition}, {transcript}",
                       "errors": edit_distance(text, asr(x)), "words": len(text)}
                for sv, embed in SV.items():
                    row[f"{sv} to prompt"] = cosine(embed(x), embed(prompt))
                    row[f"{sv} to enrolment"] = cosine(embed(x), embed(enrolment))
                rows.append(row)

SIMS = [f"{sv} to {ref}" for sv in SV for ref in ("prompt", "enrolment")]
cells = [f"{s} s, {c}, {t}" for s, c, t in CELLS]


def by_speaker(system, cell, key):
    out = {}
    for r in rows:
        if r["system"] == system and r["cell"] == cell:
            out.setdefault(r["speaker"], []).append((r["errors"], r["words"]) if key == "wer" else r[key])
    return out


def level(system, cell, key):
    values = [v for part in by_speaker(system, cell, key).values() for v in part]
    return corpus_wer(values) if key == "wer" else float(np.mean(values))


table, contrasts, ranks = {}, {}, {}
for cell in cells:
    print(cell)
    truth = {k: level("ground truth", cell, k) for k in (*SIMS, "wer")}
    for name in ("ground truth", *SYSTEMS):
        got = {k: level(name, cell, k) for k in (*SIMS, "wer")}
        table[f"{cell} / {name}"] = {**got, **{f"rho {k}": got[k] / truth[k] for k in SIMS},
                                     "delta_wer": got["wer"] - truth["wer"]}
        print(f"  {name:14s} " + "  ".join(f"{k} {got[k]:.3f} (rho {got[k] / truth[k]:.2f})" for k in SIMS)
              + f"  WER {got['wer']:5.1f}% ({got['wer'] - truth['wer']:+.1f})")
    ranks[cell] = {k: sorted(SYSTEMS, key=lambda s: level(s, cell, k), reverse=True) for k in SIMS}

BASE = "10 s, clean, correct"
print(f"\nPaired differences, 95% interval over {SPEAKERS} speakers")
for name in SYSTEMS:
    for a, b in (("6 s, clean, correct", "3 s, clean, correct"), (BASE, "6 s, clean, correct"),
                 ("15 s, clean, correct", BASE), ("10 s, noisy, correct", BASE), ("10 s, reverberant, correct", BASE),
                 ("10 s, clean, wrong", BASE), ("10 s, clean, absent", BASE), ("3 s, clean, wrong", "3 s, clean, correct")):
        entry = {}
        for key in ("SV-1 to prompt", "SV-1 to enrolment", "wer"):
            stat = corpus_wer if key == "wer" else (lambda v: float(np.mean(v)))
            entry[key] = paired_interval(stat, by_speaker(name, a, key), by_speaker(name, b, key))
        contrasts[f"{name}: {a} minus {b}"] = entry
        print(f"  {name:14s} {a:27s} - {b:21s} " + "  ".join(
            f"{k} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]" if k != "wer" else f"WER {p:+.1f} [{lo:+.1f}, {hi:+.1f}] points"
            for k, (p, lo, hi) in entry.items()))

print("\nOrder of systems by SIM (best first)")
for cell in cells:
    orders = {k: " > ".join(v) for k, v in ranks[cell].items()}
    print(f"  {cell:28s} " + ("all four measures agree: " + orders[SIMS[0]] if len(set(orders.values())) == 1 else
                              " | ".join(f"{k}: {v}" for k, v in orders.items())))

print("\nA 60 s paragraph, SIM to the enrolment per 10 s piece (SV-1, mean over speakers)")
paragraph = {}
for name, system in SYSTEMS.items():
    pieces, whole = [], []
    for spk in range(SPEAKERS):
        rng = np.random.default_rng((9, spk))
        words = random_words(words_for(10), rng)
        prompt = record(make_speaker(spk), words, rng)
        reference = SV["SV-1"](record(make_speaker(spk), random_words(words_for(15), rng), rng))
        x = system.speak(prompt, words, random_words(60 * FPS // WORD_FRAMES, rng), rng)
        pieces.append(segment_similarity(x, reference, SV["SV-1"], 10 * FPS, 5 * FPS))
        whole.append(cosine(SV["SV-1"](x), reference))
    paragraph[name] = {"whole": float(np.mean(whole)), "pieces": np.mean(pieces, 0).tolist()}
    print(f"  {name:14s} whole file {np.mean(whole):.3f}   pieces " + " ".join(f"{v:.3f}" for v in np.mean(pieces, 0)))

path = labkit.write_run(LAB, "prompt-grid", rows, {
    "question": "How do prompt length, condition and transcript change SIM and WER, and does the answer survive another SV model?",
    "workload": {"configuration": f"{SPEAKERS} synthetic speakers x {UTTERANCES} texts of {TEXT_S} s, {len(CELLS)} prompt cells"},
    "aggregated_metrics": {"table": table, "contrasts": contrasts, "ranks": ranks, "paragraph": paragraph},
    "confidence": {"method": "paired bootstrap over speakers", "confidence_level": 0.95, "intervals": "inside contrasts"},
    "known_limitations": ["synthetic parameter-set speakers and feature sequences, no audio",
                          "toy system, SV and ASR models; the size of every effect follows from toy_world.py"]})
print(f"wrote {len(rows)} rows to {path}")
