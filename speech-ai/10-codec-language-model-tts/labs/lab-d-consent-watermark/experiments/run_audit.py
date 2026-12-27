"""Lab D experiment: calibrate decision rules, then test them on slices, edits, splices and IDs.

Synthetic audio and a toy watermark. Not a test of AudioSeal.

    python experiments/run_audit.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from audit import attribute, calibrate, chance_match, flagged_fraction, islands, wilson  # noqa: E402
from toy_audio import EDITS, SLICES, SR, make_clip  # noqa: E402
from toy_seal import BITS, ToySeal  # noqa: E402

CLEAN, CLIPS, SECONDS, ALPHAS, TARGET_FPR = 80, 20, 5, (0.5, 1.0), 0.01
seal, rng = ToySeal(key=2024), np.random.default_rng(3)
rows = []

# 1. Clean clips. Even seeds calibrate, odd seeds test.
clean = {}
for kind in SLICES:
    for seed in range(CLEAN):
        scores, _ = seal.detect(make_clip(kind, SECONDS, seed))
        clean[kind, seed] = scores
        rows.append({"part": "clean", "slice": kind, "seed": seed, "fraction": flagged_fraction(scores),
                     "islands": len(islands(scores))})
cut = calibrate([flagged_fraction(s) for (_, seed), s in clean.items() if seed % 2 == 0], TARGET_FPR)
RULES = {"fraction > 0.5": lambda s: flagged_fraction(s) > 0.5,
         f"fraction > {cut:.3f} (calibrated)": lambda s: flagged_fraction(s) > cut,
         "any island": lambda s: bool(islands(s))}
print(f"clean clips of {SECONDS} s, held-out half: false positives, 95% Wilson interval")
false_positives = {}
for kind in SLICES:
    held = [s for (k, seed), s in clean.items() if k == kind and seed % 2]
    line = []
    for name, rule in RULES.items():
        hits = sum(rule(s) for s in held)
        low, high = wilson(hits, len(held))
        false_positives[f"{kind} / {name}"] = {"hits": hits, "n": len(held), "ci95": [low, high]}
        line.append(f"{name}: {hits}/{len(held)} [{low:.2f}, {high:.2f}]")
    print(f"  {kind:8s} " + "   ".join(line))

# 2. Watermarked "TTS output" (vowels) through the edit suite.
registry_bits = rng.integers(0, 2, (1000, BITS))
decoded, robustness = [], {}
print("\nwatermarked clips: detection rate per rule, message bits")
for alpha in ALPHAS:
    for edit, apply in EDITS.items():
        found, right = {name: 0 for name in RULES}, []
        for i in range(CLIPS):
            x, message = make_clip("vowels", SECONDS, 1000 + i), registry_bits[i % 10]
            marked = seal.embed(x, message, alpha)
            scores, bits = seal.detect(apply(marked))
            for name, rule in RULES.items():
                found[name] += rule(scores)
            right.append(float(np.mean(bits == message)))
            decoded.append((alpha, edit, i % 10, bits, bool(islands(scores))))
            rows.append({"part": "edit", "alpha": alpha, "edit": edit, "clip": i, "fraction": flagged_fraction(scores),
                         "islands": len(islands(scores)), "bit_accuracy": right[-1],
                         "watermark_snr_db": float(10 * np.log10(np.mean(x ** 2) / np.mean((marked - x) ** 2)))})
        robustness[f"alpha {alpha} / {edit}"] = {"bit_accuracy": float(np.mean(right)), **{
            name: {"rate": k / CLIPS, "ci95": list(wilson(k, CLIPS))} for name, k in found.items()}}
        print(f"  alpha {alpha} {edit:18s} " + "   ".join(f"{name}: {k / CLIPS:4.0%}" for name, k in found.items())
              + f"   bits {np.mean(right):.2f}")

# 3. A watermarked piece inside 10 s of unmarked sound.
print("\nsplice into 10 s of unmarked vowels, alpha 1")
splices = {}
for seconds in (0.5, 1, 2, 5):
    found, overlap = {name: 0 for name in RULES}, []
    for i in range(CLIPS):
        clip, piece = make_clip("vowels", 10, 2000 + i), make_clip("vowels", seconds, 3000 + i)
        start = int(rng.integers(0, len(clip) - len(piece)))
        clip[start:start + len(piece)] = seal.embed(piece, registry_bits[0])
        scores, _ = seal.detect(clip)
        for name, rule in RULES.items():
            found[name] += rule(scores)
        truth = np.zeros(len(clip), bool)
        truth[start:start + len(piece)] = True
        guess = np.zeros(len(clip), bool)
        for a, b in islands(scores):
            guess[a * 640:b * 640] = True
        overlap.append(float((truth & guess).sum() / (truth | guess).sum()))
        rows.append({"part": "splice", "seconds": seconds, "clip": i, "fraction": flagged_fraction(scores), "iou": overlap[-1]})
    splices[f"{seconds} s"] = {**{k: v / CLIPS for k, v in found.items()}, "median_iou": float(np.median(overlap))}
    print(f"  {seconds} s: " + "   ".join(f"{k}: {v / CLIPS:4.0%}" for k, v in found.items())
          + f"   median overlap of islands with the truth {np.median(overlap):.2f}")

# 4. Whose watermark is it? All edits together; the true IDs are the first ten.
print("\nattribution over all edited clips, both alphas")
attribution = {}
for registered in (10, 100, 1000):
    ids = {f"id{j}": tuple(registry_bits[j]) for j in range(registered)}
    for tolerated in (0, 2):
        for gate in (False, True):
            answers = [(attribute(bits, ids, tolerated), f"id{true}") for _, _, true, bits, seen in decoded if seen or not gate]
            correct, wrong = sum(a == t for a, t in answers), sum(a not in (None, t) for a, t in answers)
            key = f"N={registered}, up to {tolerated} wrong bits, " + ("only detected clips" if gate else "every clip")
            attribution[key] = {"clips": len(answers), "correct": correct, "wrong_id": wrong,
                                "chance_for_a_random_message": chance_match(BITS, registered, tolerated)}
            print(f"  {key:52s} correct {correct:3d}  wrong ID {wrong:3d}  no answer {len(answers) - correct - wrong:3d}"
                  f"  of {len(answers)}   chance match {chance_match(BITS, registered, tolerated):.3f}")

path = labkit.write_run(LAB, "audit", rows, {
    "question": "Which rule finds edited and spliced watermarks at a controlled false-positive rate, and when is an ID safe to name?",
    "workload": {"configuration": f"toy watermark; {CLEAN} clean clips per slice, {CLIPS} marked clips per cell, {SR} Hz"},
    "aggregated_metrics": {"calibrated_fraction": cut, "false_positives": false_positives, "robustness": robustness,
                           "splices": splices, "attribution": attribution},
    "confidence": {"method": "Wilson interval over clips", "confidence_level": 0.95, "intervals": "inside metrics"},
    "known_limitations": ["toy correlator watermark, not AudioSeal", "synthetic sound, no human speech",
                          "audible quality is not measured; only the watermark-to-signal ratio is logged"]})
print(f"wrote {len(rows)} rows to {path}")
