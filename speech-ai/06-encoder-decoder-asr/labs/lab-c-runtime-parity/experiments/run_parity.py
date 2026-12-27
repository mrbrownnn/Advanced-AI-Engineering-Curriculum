"""Lab C experiment 2: replay the same files through each runtime, default and aligned.

One simulated decoder sits behind every runtime, so what differs is configuration, chunking
and an assumed 10% share of windows that decode differently. Times are simulated.

    python experiments/run_parity.py
"""
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-seek-guard-telemetry")
from attribution import recovered_words, silent_insertions  # noqa: E402
from parity import active_guards, align, disagreement, first_divergence, one_at_a_time  # noqa: E402
from runtimes import RUNTIMES, run, simulated_seconds  # noqa: E402
from toy_longform import make_recording  # noqa: E402
from wordtools import edit_distance  # noqa: E402

FILES = [make_recording(700 + i) for i in range(8)]
TOKEN_THRESHOLD = 1.35                       # the value the transformers docstring names (Lesson 6.6)
reference = RUNTIMES["openai"]
base = [run(reference, r)[0] for r in FILES]
rows, table = [], {}


def words(segments):
    return [w for *_, ws in segments for w in ws]


def score(label, config):
    out = dict.fromkeys(("errors", "words", "silent_insertions", "short_lost", "short_replies", "retries", "skipped"), 0)
    gap, seconds, audio = [], 0.0, 0.0
    for rec, ref_segments in zip(FILES, base):
        segments, log = run(config, rec)
        truth = [w for u in rec.utterances for w in u.words]
        short = [(u.start, u.end, list(u.words)) for u in rec.utterances if len(u.words) <= 2]
        r = {"label": label, "file": rec.seed, "errors": edit_distance(truth, words(segments)), "words": len(truth),
             "silent_insertions": silent_insertions(segments, [(u.start, u.end) for u in rec.utterances]),
             "short_lost": sum(recovered_words(u, segments) == 0 for u in short), "short_replies": len(short),
             "retries": sum(x["attempts"] - 1 for x in log), "skipped": sum(x["skipped"] for x in log)}
        for k in out:
            out[k] += r[k]
        gap.append(disagreement(words(ref_segments), words(segments)))
        seconds, audio = seconds + simulated_seconds(log, config.batched), audio + rec.duration
        rows.append({**r, "disagreement": gap[-1], "first_divergence_s": first_divergence(ref_segments, segments)})
    out.update(wer=out["errors"] / out["words"], disagreement=sum(gap) / len(gap),
               simulated_rtf=seconds / audio, active_guards=sorted(active_guards(config)))
    table[label] = out
    print(f"{label:58s} disagree {out['disagreement']:.3f} WER {out['wer']:.3f} silent-ins {out['silent_insertions']:3} "
          f"short lost {out['short_lost']:3}/{out['short_replies']} retries {out['retries']:2} skipped {out['skipped']:2} "
          f"RTF* {out['simulated_rtf']:.4f} {out['active_guards']}")


score("openai / default", reference)
for name, c in RUNTIMES.items():
    if name != "openai":
        aligned = align(c, reference, TOKEN_THRESHOLD)
        score(f"{name} / default", c)
        score(f"{name} / aligned", aligned)
        for field, variant in one_at_a_time(c, aligned).items():
            score(f"{name} / default, only {field}", variant)

tf = RUNTIMES["transformers"]
copied = replace(tf, ratio_threshold=2.4, logprob_threshold=-1.0, no_speech_threshold=0.6)
score("BREAK incident 06.1: thresholds copied, no tuple", copied)
score("BREAK + temperature tuple, 2.4 on token bytes", replace(copied, temperatures=reference.temperatures))
score("BREAK + temperature tuple, 1.35 on token bytes",
      replace(copied, temperatures=reference.temperatures, ratio_threshold=1.35))
seq = RUNTIMES["faster sequential"]
score("BREAK sequential to batched", RUNTIMES["faster batched"])
score("BREAK batched, vad_filter off", replace(RUNTIMES["faster batched"], vad_onset=None))
score("BREAK batched, timestamps on", replace(RUNTIMES["faster batched"], timestamps=True))
score("BREAK batched, both back", replace(RUNTIMES["faster batched"], vad_onset=None, timestamps=True))
path = labkit.write_run(LAB, "parity", rows, {
    "question": "How much of the difference between runtimes is configuration?",
    "workload": {"configuration": "8 simulated 20 min timelines"},
    "aggregated_metrics": table,
    "known_limitations": ["one simulated decoder behind every runtime, so aligned sequential runs agree by "
                          "construction up to the assumed redraw share", "some defaults are assumed, see runtimes.py",
                          "RTF is simulated"]})
print(f"wrote {len(rows)} rows to {path}")
