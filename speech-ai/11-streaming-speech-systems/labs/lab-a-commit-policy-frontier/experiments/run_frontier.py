"""Lab A: commit policy x chunk size, then three breaks. SIMULATED recogniser and clock.

    python experiments/run_frontier.py
"""
import pathlib
import statistics as st
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from commit_policies import AlignAtt, LocalAgreement2  # noqa: E402
from metrics import commit_latencies, revisions, wer  # noqa: E402
from stream import FixedDelay, run_stream  # noqa: E402
from toy_recognizer import FRAME_S, ToyRecognizer, make_speech  # noqa: E402

SEEDS, DURATION = (0, 1, 2, 3), 120.0
POLICIES = {"LocalAgreement-2": lambda: LocalAgreement2(), "fixed delay 0.5 s": lambda: FixedDelay(0.5)}
for theta in (0, 10, 25, 50):
    for trunc in (True, False):
        name = f"AlignAtt {theta:2d} frames, truncation handling {'on' if trunc else 'off'}"
        POLICIES[name] = lambda theta=theta, trunc=trunc: AlignAtt(theta, trunc)
rows = []


def cell(tag, make, C, seeds=SEEDS, duration=DURATION, cut=False, rec_args=None, repeats=0.04, **kw):
    """Run every seed and return means over recordings."""
    out = []
    for seed in seeds:
        rec = ToyRecognizer(make_speech(seed, duration, C if cut else None, repeats), seed, **(rec_args or {}))
        run = run_stream(rec, make(), C, **kw)
        lat = commit_latencies(rec.speech, run.commits)
        out.append({"experiment": tag, "chunk_s": C, "seed": seed, "latency_mean_s": st.mean(lat),
                    "latency_p95_s": st.quantiles(lat, n=20)[-1],
                    "revisions_per_word": revisions(run.displays) / len(run.commits),
                    "wer_vs_offline": wer(rec.offline(), run.texts),
                    "cut_words_committed": sum(t.endswith("-") for t in run.texts) / len(run.texts),
                    "tc_mean_s": st.mean(u["tc"] for u in run.updates),
                    "busy_share": sum(u["tc"] for u in run.updates) / (rec.speech[-1].end + 1.5)})
    rows.extend(out)
    return {k: st.mean(o[k] for o in out) for k in out[0] if k not in ("experiment", "seed")}


def show(name, r):
    print(f"C={r['chunk_s']:<4} {name:44s} latency {r['latency_mean_s']:.2f} (p95 {r['latency_p95_s']:.2f}) s  "
          f"rev/word {r['revisions_per_word']:.2f}  WER {r['wer_vs_offline']:.3f}  "
          f"cut {r['cut_words_committed']:.3f}  busy {r['busy_share']:.2f}")


table, gaps = {}, {}
for C in (0.5, 1.0, 2.0):
    for name, make in POLICIES.items():
        table[f"C={C} / {name}"] = r = cell(name, make, C)
        show(name, r)
    base = table[f"C={C} / LocalAgreement-2"]["latency_mean_s"]
    for theta in (0, 10, 25, 50):
        saved = base - table[f"C={C} / AlignAtt {theta:2d} frames, truncation handling on"]["latency_mean_s"]
        gaps[f"C={C} / {theta} frames"] = {"saved_s": saved, "hypothesis_s": C - theta * FRAME_S}
        print(f"    AlignAtt {theta:2d}: commits {saved:.2f} s sooner; hypothesis {C - theta * FRAME_S:.2f} s")

print("\nWhere does the attention peak inside a word? (C=1, 25 frames; assumption of the toy)")
position = {}
for pos in (0.3, 0.6, 1.0):
    a = cell(f"attn {pos}", lambda: AlignAtt(25), 1.0, rec_args={"attn_pos": pos})
    position[str(pos)] = table["C=1.0 / LocalAgreement-2"]["latency_mean_s"] - a["latency_mean_s"]
    print(f"    peak at {pos:.0%} of the word: {position[str(pos)]:.2f} s sooner; hypothesis 0.50 s")

print("\nSame recordings without repeated words (C=1): what did the seam guard cost?")
seam = {}
for name in ("LocalAgreement-2", "AlignAtt 50 frames, truncation handling on"):
    seam[name] = r = cell(f"no repeats / {name}", POLICIES[name], 1.0, repeats=0.0)
    show(name, r)

print("\nBreak 1: words cut exactly at chunk ends (C=1)")
breaks = {}
for name in POLICIES:
    breaks[f"cut / {name}"] = r = cell(f"cut / {name}", POLICIES[name], 1.0, cut=True)
    show(name, r)

print("\nBreak 2: 20 minutes, one stream, trimming on and off (C=1)")
for trim in (15.0, None):
    rec = ToyRecognizer(make_speech(9, 1200.0), 9)
    run = run_stream(rec, LocalAgreement2(), 1.0, trim_s=trim)
    parts = []
    for lo in range(0, 1200, 300):
        us = [u for u in run.updates if lo <= u["now"] < lo + 300]
        parts.append({"from_s": lo, "tc_mean_s": st.mean(u["tc"] for u in us), "updates": len(us),
                      "buffer_max_s": max(u["buffer_s"] for u in us)})
        rows.append({"experiment": f"20 min / trim {trim}", **parts[-1]})
    breaks[f"20 min / trim {trim}"] = parts
    print(f"  trim {trim}: " + "; ".join(f"{p['from_s']}s t_c {p['tc_mean_s']:.2f} s, {p['updates']} updates"
                                        for p in parts))

print("\nVAD control: finalise after 0.5 s of silence (C=1)")
for name in ("LocalAgreement-2", "AlignAtt 25 frames, truncation handling on"):
    breaks[f"vad / {name}"] = r = cell(f"vad / {name}", POLICIES[name], 1.0, vad_finish_s=0.5)
    show(name, r)

path = labkit.write_run(LAB, "frontier", rows, {
    "question": "How do chunk size and commit policy trade latency against stability and accuracy?",
    "workload": {"configuration": f"{len(SEEDS)} synthetic recordings x {DURATION:.0f} s per cell"},
    "aggregated_metrics": {"frontier": table, "saved_vs_hypothesis": gaps, "attention_position": position,
                           "no_repeats": seam, "breaks": breaks},
    "known_limitations": ["simulated recogniser and compute time; no audio, no model",
                          "latency covers correctly recognised words only"]})
print(f"wrote {len(rows)} rows to {path}")
