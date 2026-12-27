"""Lab D experiment 1: detection matrix, false alarms, a mixed corpus, a library change, and a replay.

    python experiments/run_guard.py
"""
import pathlib
import sys
from dataclasses import asdict, replace

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-c-loudness-normalization")
from corpus import FAULTS, FS, VERSIONS, Clip, clean_clip, convert, store  # noqa: E402
from guard import Contract, compute_stats, first_divergence, violations  # noqa: E402
from signals import to_int16, utterance  # noqa: E402

RULES = ["duration", "peak", "clipping", "level", "bandwidth", "holes"]
SPEC = Contract()
EXTENDED = Contract(max_hole_fraction=0.05)     # chosen on seed 10 clips, tested on seed 0 clips below
rows, matrix = [], {}


def judge(name, clips, contract=EXTENDED):
    """Log every clip. Return the per-rule counts, with the hole rule kept apart."""
    out = []
    for i, c in enumerate(clips):
        s = compute_stats(c.x, c.rate, c.header_seconds)
        v = violations(s, contract)
        rows.append({"set": name, "clip": i, **asdict(s), "violations": v})
        out.append(v)
    m = {r: sum(r in v for v in out) for r in RULES}
    return {**m, "n": len(out), "detected_spec_rules": sum(any(r != "holes" for r in v) for v in out),
            "detected_with_holes": sum(bool(v) for v in out)}


def show(name, m):
    print(f"  {name:28s}" + "".join(f"{m[r]:>10d}" for r in RULES)
          + f"{m['detected_spec_rules']:>12d}{m['detected_with_holes']:>12d}  of {m['n']}")


calib = [clean_clip(np.random.default_rng((10, i))) for i in range(50)]
hole = [compute_stats(c.x, c.rate, c.header_seconds).hole_fraction for c in calib]
print(f"calibration clips: hole fraction up to {max(hole):.3f}, limit set to {EXTENDED.max_hole_fraction}")

clean = [clean_clip(np.random.default_rng((0, i))) for i in range(100)]
print(f"clips that break each rule\n  {'':28s}" + "".join(f"{r:>10s}" for r in RULES) + "   any (spec)  any (+holes)")
matrix["clean"] = judge("clean", clean)
show("clean", matrix["clean"])
for fault, apply in FAULTS.items():
    matrix[fault] = judge(fault, [apply(c, np.random.default_rng((1, i))) for i, c in enumerate(clean)])
    show(fault, matrix[fault])

print("clean, but not like the calibration set")
stress = {"noise-free, two syllables": lambda i: utterance(np.random.default_rng((2, i)), FS, 2, -26, -110)[0],
          "noise-free, six syllables": lambda i: utterance(np.random.default_rng((3, i)), FS, 6, -26, -110)[0]}
for name, make in stress.items():
    clips = [Clip(store(x), FS, len(x) / FS) for x in (make(i) for i in range(100))]
    matrix[name] = judge(name, clips)
    show(name, matrix[name])

# Source rates in the proportions of Lesson 1.6. ASSUMPTION: 5% of the 44.1/48 kHz files hold old 8 kHz audio.
HOURS = {48000: 17733, 44100: 23503, 24000: 1084, 22050: 8459, 16000: 988, 12000: 0.5, 11025: 40, 8000: 182}
rng = np.random.default_rng(4)
rates = rng.choice(list(HOURS), 400, p=np.array(list(HOURS.values())) / sum(HOURS.values()))
mixed, truth, header = [], [], []
for i, rate in enumerate(int(r) for r in rates):
    c = clean_clip(np.random.default_rng((5, i)), syllables=3)
    hidden = rate >= 44100 and rng.random() < 0.05
    x = store(convert(c.x, FS, 8000)) if hidden or rate == 8000 else c.x
    at = 8000 if hidden or rate == 8000 else FS
    x = store(convert(store(convert(x, at, rate)), rate, FS))
    mixed.append(replace(c, x=x, header_seconds=len(x) / FS))
    truth.append(hidden or rate < 14000)        # true content below 7 kHz
    header.append(rate < 14000)
flag = ["bandwidth" in violations(compute_stats(c.x, c.rate, c.header_seconds), SPEC) for c in mixed]
truth, header, flag = map(np.array, (truth, header, flag))
mix = {"clips": len(mixed), "truly_narrow": int(truth.sum()), "found_by_header_rate": int((header & truth).sum()),
       "found_by_bandwidth": int((flag & truth).sum()), "false_alarms_bandwidth": int((flag & ~truth).sum())}
print(f"mixed corpus: {mix}")

print("library version 1.0 against 1.1, 44.1 -> 16 kHz, same 100 files")
files = [to_int16(convert(c.x, FS, 44100)) / 32768 for c in clean]
builds = {v: [convert(x, 44100, FS, *VERSIONS[v]) for x in files] for v in VERSIONS}
version = {}
for v, xs in builds.items():
    version[v] = judge(f"version {v}", [Clip(x, FS, len(x) / FS) for x in xs])
    show(f"version {v}", version[v])
diffs = [float(np.abs(a - b).max()) for a, b in zip(*builds.values())]
version["max_abs_diff_range"] = [min(diffs), max(diffs)]
print(f"  replay: largest sample difference per file {min(diffs):.4f} to {max(diffs):.4f}; "
      f"{sum(d > 1e-4 for d in diffs)} of 100 files differ")

print("Incident 01.1 replay: agent on the left, customer on the right, 48 kHz")
agent, customer = (convert(clean[i].x[:32000], FS, 48000) for i in (0, 1))
call = np.stack([agent, customer], axis=1)
OLD = [("channels", lambda x: x[:, 1]), ("resample", lambda x: convert(x, 48000, FS)), ("level", lambda x: x)]
NEW = [("channels", lambda x: x.mean(axis=1)), ("resample", lambda x: convert(x, 48000, FS, *VERSIONS["1.1"])),
       ("level", lambda x: x / np.abs(x).max())]
incident = {"new path": first_divergence(OLD, NEW, call)}
for i, (stage, _) in enumerate(OLD):
    swapped = [NEW[j] if j == i else OLD[j] for j in range(len(OLD))]
    incident[f"only {stage} swapped"] = first_divergence(OLD, swapped, call)
for k, v in incident.items():
    print(f"  {k:24s} first divergence {v}")

path = labkit.write_run(LAB, "guard", rows, {
    "question": "Which rule catches which fault, at what false-alarm rate, and what does no rule catch?",
    "workload": {"configuration": "100 synthetic clips per fault; thresholds fixed before the test clips"},
    "aggregated_metrics": {"matrix": matrix, "mixed_corpus": mix, "library_version": version,
                           "incident_replay": {k: list(v) if v else None for k, v in incident.items()}},
    "known_limitations": ["synthetic clips and synthetic faults", "the codec is a toy that empties bins, not MP3",
                          "the 5% hidden narrowband share is an assumption"]})
print(f"wrote {len(rows)} rows to {path}")
