"""Lab A experiment 2: language policy and feature mismatch on a toy recognizer.

Audio is synthetic and the recognizer is a small linear model, not Whisper.

    python experiments/run_language.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import numpy as np  # noqa: E402
from geometry import WINDOW_SAMPLES, check_features, pad_or_trim, plan_windows  # noqa: E402
from language import choose_languages, detect_language  # noqa: E402
from tokens import build_table  # noqa: E402
from toy_checkpoint import ToyCheckpoint, log_mel, make_file  # noqa: E402
from wordtools import edit_distance, wer  # noqa: E402

FILES = {"en 35 s, x01 145 s": [("en", 35), ("x01", 145)],
         "x01 35 s, en 145 s": [("x01", 35), ("en", 145)],
         "x01 35 s, x02 145 s": [("x01", 35), ("x02", 145)],
         "silence 30 s, x02 60 s": [("silence", 30), ("x02", 60)]}
rows, summary = [], {}
models = {"80 bins, 99 languages": ToyCheckpoint(80, 99), "128 bins, 100 languages": ToyCheckpoint(128, 100)}

for model_name, model in models.items():
    table = build_table(model.languages)
    for file_i, (file_name, parts) in enumerate(FILES.items()):
        audio, words = make_file(parts, seed=20 + file_i, pitch=150)
        plan = plan_windows(len(audio))
        mels = [log_mel(pad_or_trim(audio[w.start: w.start + w.real_samples]), model.n_mels) for w in plan]
        for m in mels:
            check_features(m, model.n_mels)
        logits = [model.first_step(m, table) for m in mels]
        refs = [[w for at, w in words if p.start <= at < p.start + WINDOW_SAMPLES] for p in plan]
        main_language = max(parts, key=lambda p: p[1])[0]
        for policy in ("once", "per_window", "forced"):
            used = choose_languages(logits, table, policy, main_language)
            errors = 0
            for i, (m, z, lang) in enumerate(zip(mels, logits, used)):
                hyp = model.transcribe(m, lang)
                errors += edit_distance(refs[i], hyp)
                seen, p, mass = detect_language(z, table)
                rows.append({"checkpoint": model_name, "file": file_name, "policy": policy, "window": i,
                             "detected": seen, "probability": p, "mass_before_mask": mass, "used": lang,
                             "reference_words": len(refs[i]), "wer": wer(refs[i], hyp) if refs[i] else None})
                if policy == "per_window":
                    print(f"{model_name:24s} {file_name:24s} window {i}: {seen:4s} p={p:.3f} mass={mass:.4f} "
                          f"WER {wer(refs[i], hyp):.2f}")
            summary[f"{model_name} / {file_name} / {policy}"] = errors / sum(map(len, refs))
for key, value in summary.items():
    print(f"{key:66s} WER {value:.3f}")

# BREAK: 80-bin features for the 128-bin checkpoint, first as they are, then "repaired" by padding.
big = models["128 bins, 100 languages"]
audio, words = make_file([("en", 30)], seed=40)
small, right, ref = log_mel(audio, 80), log_mel(audio, 128), [w for _, w in words]
try:
    big.transcribe(small, "en")
    crash = "no error"
except ValueError as e:
    crash = str(e)
table = build_table(big.languages)
broken = {"crash": crash}
for name, mel in {"correct 128 bins": right, "80 bins zero-padded": np.pad(small, ((0, 48), (0, 0))),
                  "80 bins stretched": small[np.arange(128) * 80 // 128]}.items():
    lang, p, _ = detect_language(big.first_step(mel, table), table)
    broken[name] = {"wer": wer(ref, big.transcribe(mel, "en")), "detected": lang, "probability": p}
print("feature mismatch:", broken)
path = labkit.write_run(LAB, "language", rows, {
    "question": "What does one language decision cost on a two-language file?",
    "workload": {"configuration": "synthetic vowels, 0.5 s words, 30 s windows", "files": list(FILES)},
    "aggregated_metrics": {"wer": summary, "feature_mismatch": broken},
    "known_limitations": ["toy linear recognizer, not Whisper", "lexicons are disjoint, so a wrong language "
                          "gives wrong words by construction", "the language prior is assumed"]})
print(f"wrote {len(rows)} rows to {path}")
