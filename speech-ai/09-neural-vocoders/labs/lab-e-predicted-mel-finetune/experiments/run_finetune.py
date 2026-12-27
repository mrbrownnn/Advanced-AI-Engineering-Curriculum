"""Lab E: fine-tune a toy vocoder on teacher-forced predicted mels, then on mismatched ones.

    python experiments/run_finetune.py
"""
import pathlib
import sys
from dataclasses import replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-mel-contract-diff", "lab-c-vocoder-families")
from acoustic import AcousticModel, make_clip, texts  # noqa: E402
from contract import HIFIGAN_V1  # noqa: E402
from finetune import (check_pair, choose_steps, decide, implied_mel, spectral_error,  # noqa: E402
                      split_clips)
from melspec import filterbank, log_mel  # noqa: E402
from metrics import paired_interval  # noqa: E402
from toyvoc import Backbone, fit  # noqa: E402
from voices import speakers  # noqa: E402

C, STEPS = HIFIGAN_V1, (100, 300, 900)
MIN_GAIN, MARGIN = 0.02, 0.05                 # nats; declared before the first run
OTHER = replace(C, f_max=None)                # the mismatched extractor of BREAK
people, scripts = speakers(24), texts(10)
names = [p.name for p in people]
clips = [make_clip(p, t, scripts[t], C, seed=100 * i + t) for i, p in enumerate(people) for t in
         (range(7) if i < 12 else (7, 8, 9))]
parts = split_clips(clips, names[12:16], names[16:], (7, 8, 9))
train = parts["train"]
bank, rows = filterbank(C), []


def stack(field, group):
    return np.concatenate([getattr(c, field) for c in group])


def tune(model, mels, steps):
    for c, m in zip(train, mels):
        check_pair(len(m), len(c.audio), C.hop)
    return fit(model, np.concatenate(mels), stack("mag", train), stack("f0", train), steps, lr=5e-4, seed=1)


def errors(model, group, feed):
    """Per-clip errors when each clip is vocoded from feed(clip)."""
    out = []
    for c in group:
        mel = feed(c)
        log_mag = model.predict(mel.T)[0]
        out.append({"spectral": spectral_error(log_mag, c),
                    "mel_vs_input": float(np.abs(implied_mel(log_mag, bank, C.log_floor) - mel).mean()),
                    "mel_vs_truth": float(np.abs(implied_mel(log_mag, bank, C.log_floor) - c.mel).mean())})
    return {k: np.array([o[k] for o in out]) for k in out[0]}


base = fit(Backbone(C), stack("mel", train), stack("mag", train), stack("f0", train), 600)
others = [make_clip(p, t, s, C, seed=5000 + 10 * i + t) for i, p in enumerate(speakers(24, seed=9))
          for t, s in enumerate(texts(4, seed=3))]
universal = fit(Backbone(C, seed=2, width=384), stack("mel", others), stack("mag", others), stack("f0", others), 700)

tts = AcousticModel(train, [c.mel for c in train])
bad_mel = {id(c): log_mel(c.audio, OTHER).T for c in train}
bad_tts = AcousticModel(train, [bad_mel[id(c)] for c in train])
truth = lambda c: c.mel  # noqa: E731
models = {0: base, **{s: tune(base, [tts.teacher_forced(c) for c in train], s) for s in STEPS}}
last = STEPS[-1]
bad_model = tune(base, [bad_tts.teacher_forced(c) for c in train], last)
control = {s: tune(base, [c.mel for c in train], s) for s in STEPS}      # same extra steps, ground-truth mels

val, test = parts["validation"], parts["test"]
chosen = choose_steps({s: errors(m, val, tts.teacher_forced)["spectral"].mean() for s, m in models.items()},
                      {s: errors(m, val, truth)["spectral"].mean() for s, m in models.items()}, MARGIN)
who = [c.speaker for c in test]
systems = {**{f"tuned {s}" if s else "base": m for s, m in models.items()}, "universal": universal,
           **{f"control {s}": m for s, m in control.items()}, f"mismatch-tuned {last}": bad_model}
feeds = {"truth": truth, "predicted": tts.teacher_forced, "mismatched": bad_tts.teacher_forced}
scores = {(name, feed): errors(m, test, f) for name, m in systems.items() for feed, f in feeds.items()}
table = {}
print(f"test: {len(test)} clips, {len(set(who))} unseen speakers, unseen texts. Errors in nats, lower is better")
for (name, feed), e in scores.items():
    table[f"{name} / {feed}"] = {k: v.mean() for k, v in e.items()}
    rows += [{"system": name, "feed": feed, "speaker": c.speaker, "text": c.text, **{k: v[i] for k, v in e.items()}}
             for i, c in enumerate(test)]
for name in systems:
    print(f"{name:20s} " + "  ".join(f"{f}: spec {scores[name, f]['spectral'].mean():.3f} in "
                                     f"{scores[name, f]['mel_vs_input'].mean():.3f} true {scores[name, f]['mel_vs_truth'].mean():.3f}"
                                     for f in feeds))


def compare(a, b, feed_a, feed_b=None):
    """Interval of error(a) - error(b): positive means b is better."""
    return paired_interval(scores[b, feed_b or feed_a]["spectral"], scores[a, feed_a]["spectral"], who)


decisions = {}
for s in STEPS:
    gain, regression = compare("base", f"tuned {s}", "predicted"), compare(f"tuned {s}", "base", "truth")
    decisions[s] = {"gain": gain, "regression": regression, "decision": decide(gain, regression, MIN_GAIN, MARGIN),
                    "gain_over_control": compare(f"control {s}", f"tuned {s}", "predicted"),
                    "gain_over_universal": compare("universal", f"tuned {s}", "predicted")}
    print(f"{s:4d} steps: {decisions[s]['decision']:12s} " + "  ".join(
        "{} {:+.3f} [{:+.3f}, {:+.3f}]".format(k, *v) for k, v in decisions[s].items() if k != "decision"))
print(f"validation picks {chosen} steps under a margin of {MARGIN}")
broken = {"absorbed: base - mismatch-tuned, on mismatched": compare("base", f"mismatch-tuned {last}", "mismatched"),
          "left: mismatch-tuned on mismatched - tuned on matched":
              compare(f"mismatch-tuned {last}", f"tuned {last}", "mismatched", "predicted"),
          "side effect: mismatch-tuned - base, on correct truth mels": compare(f"mismatch-tuned {last}", "base", "truth"),
          "side effect: mismatch-tuned - tuned, on correct predicted mels":
              compare(f"mismatch-tuned {last}", f"tuned {last}", "predicted")}
for k, v in broken.items():
    print("BREAK {}: {:+.3f} [{:+.3f}, {:+.3f}]".format(k, *v))

path = labkit.write_run(LAB, "finetune", rows, {
    "question": "Does tuning on predicted mels help unseen speakers and texts without hurting ground-truth mels?",
    "workload": {"configuration": f"toy vocoder and toy acoustic model; {len(train)} train, {len(val)} validation, "
                                  f"{len(test)} test clips; min gain {MIN_GAIN}, margin {MARGIN} nats"},
    "aggregated_metrics": {"mean_errors": table, "decisions": {str(k): v for k, v in decisions.items()},
                           "chosen_steps": chosen, "mismatched_extractor": broken},
    "confidence": {"method": "paired bootstrap over speakers", "confidence_level": 0.95, "intervals": "in place"},
    "known_limitations": ["regression toys, no adversarial loss, no waveform", "synthetic audio", "no listening test"]})
print(f"wrote {len(rows)} rows to {path}")
