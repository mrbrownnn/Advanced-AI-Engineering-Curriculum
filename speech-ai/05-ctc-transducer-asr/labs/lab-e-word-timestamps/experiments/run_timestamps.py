"""Lab E: word-time errors of three methods, their bias, a fixed-offset repair, and three breaks.

Synthetic features with exact reference times; tiny trained CTC models. No audio, no human references.

    python experiments/run_timestamps.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from align import fit_offset, forced_align, group_words, merge_spans, spike_words, summarize, to_seconds  # noqa: E402
from align_toy import MODELS, TOKENIZER, WORD_STARTS, WORDS, load, utterances  # noqa: E402
from ctc_model import greedy_ids, log_posteriors  # noqa: E402
from toy_speech import HOP  # noqa: E402

N, TOLERANCE = 120, 0.05
models = {name: load(name) for name in MODELS}
rows = []


def measure(name, data, split):
    """Per method: lists (one per utterance) of (start error, end error, word duration)."""
    k = MODELS[name][0]
    out, correct, blank_frames, word_frames = {"spikes": [], "span edges": []}, 0, 0, 0
    for i, u in enumerate(data):
        lp = log_posteriors(models[name], u)
        ref = u.word_times
        path, _ = forced_align(lp, TOKENIZER.encode(u.words))
        for a, b in ref:
            inside = path[int(np.ceil(a / (HOP * k))):int(b / (HOP * k))]
            blank_frames += int((inside == 0).sum())
            word_frames += len(inside)
        found = {"span edges": group_words(merge_spans(path), WORD_STARTS)}
        if TOKENIZER.decode(greedy_ids(lp)) == u.words:          # spikes need the right words
            correct += 1
            found["spikes"] = spike_words(lp, WORD_STARTS)
        for method, frames in found.items():
            est = to_seconds(frames, HOP, k)
            errs = [(e[0] - r[0], e[1] - r[1], r[1] - r[0]) for e, r in zip(est, ref)]
            out[method].append((i, errs))
            rows.extend({"model": name, "method": method, "split": split, "utt": i, "word": u.words[j], "start_error": a,
                         "end_error": b, "duration": c} for j, (a, b, c) in enumerate(errs))
    # Compare the two methods on the same utterances.
    keep = {i for i, _ in out["spikes"]}
    same = [e for i, e in out["span edges"] if i in keep]
    return {"spikes": [e for _, e in out["spikes"]], "span edges": same, "span edges, all": [e for _, e in out["span edges"]]}, \
        {"greedy_correct_utterances": correct / len(data), "in_word_frames_on_blank": blank_frames / max(word_frames, 1)}


def column(errs, c):
    return [[e[c] for e in u] for u in errs]


dev, test, noisy = utterances(60, 10), utterances(N, 11), utterances(N, 11, noise=0.9)
table, peaky, offsets = {}, {}, {}
for name, (k, _) in MODELS.items():
    half = HOP * k / 2
    dev_err, _ = measure(name, dev, "dev")
    for split, data in (("clean", test), ("noisy", noisy)):
        errs, info = measure(name, data, split)
        peaky[f"{name} / {split}"] = info
        print(f"\n{name}, {split}: half a frame {1000 * half:.0f} ms, greedy text correct {info['greedy_correct_utterances']:.2f}, "
              f"in-word frames on blank {info['in_word_frames_on_blank']:.2f}")
        for method, e in errs.items():
            if len(e) < 10:
                print(f"  {method:16s} only {len(e)} utterances with the right greedy text: not reported")
                continue
            cell = {side: summarize(column(e, c), TOLERANCE) for c, side in enumerate(("start", "end"))}
            for c, side in enumerate(("start", "end")):
                shift = fit_offset(np.concatenate(column(dev_err[method], c)))
                cell[f"{side}_after_dev_offset"] = summarize([[x + shift for x in u] for u in column(e, c)], TOLERANCE)
                cell[f"{side}_offset"] = shift
            flat = np.array([w for u in e for w in u])
            q = np.quantile(flat[:, 2], [1 / 3, 2 / 3])
            third = np.searchsorted(q, flat[:, 2])
            cell["start_median_by_duration_third"] = [float(np.median(flat[third == j, 0])) for j in range(3)]
            cell["end_median_by_duration_third"] = [float(np.median(flat[third == j, 1])) for j in range(3)]
            table[f"{name} / {split} / {method}"] = cell
            s, d = cell["start"], cell["end"]
            print(f"  {method:16s} start median {1000 * s['median']:+6.1f} ms [{1000 * s['median_ci95'][0]:+.1f}, {1000 * s['median_ci95'][1]:+.1f}] "
                  f"MAE {1000 * s['mae']:5.1f} -> {1000 * cell['start_after_dev_offset']['mae']:5.1f} | end median {1000 * d['median']:+6.1f} "
                  f"[{1000 * d['median_ci95'][0]:+.1f}, {1000 * d['median_ci95'][1]:+.1f}] MAE {1000 * d['mae']:5.1f} -> "
                  f"{1000 * cell['end_after_dev_offset']['mae']:5.1f} | within 50 ms {s['within_tolerance']:.2f} / {d['within_tolerance']:.2f} "
                  f"| end by duration third {[round(1000 * x) for x in cell['end_median_by_duration_third']]}")

# BREAK 1: a wrong transcript (one word replaced). The aligner still answers.
rng = np.random.default_rng(0)
name, k = "plain 4x", 4
right, wrong, one_wrong, one_right = [], [], [], []
for u in test:
    lp = log_posteriors(models[name], u)
    words = list(u.words)
    j = int(rng.integers(len(words)))
    words[j] = next(w for w in rng.permutation(WORDS) if w != u.words[j])
    try:
        path, score = forced_align(lp, TOKENIZER.encode(words))
    except ValueError:
        continue
    est = to_seconds(group_words(merge_spans(path), WORD_STARTS), HOP, k)
    one_wrong.append(abs(est[j][0] - u.word_times[j][0]))
    wrong.append(score / len(lp))
    path, score = forced_align(lp, TOKENIZER.encode(u.words))
    right.append(score / len(lp))
    one_right.append(abs(to_seconds(group_words(merge_spans(path), WORD_STARTS), HOP, k)[j][0] - u.word_times[j][0]))
auc = float(np.mean([a > b for a in right for b in wrong]))
print(f"\nwrong word in the transcript: {len(wrong)} of {len(test)} still aligned; median |start error| of that word "
      f"{1000 * np.median(one_wrong):.0f} ms ({1000 * np.median(one_right):.0f} ms with the right transcript); log-score per frame {np.mean(right):.3f} right, {np.mean(wrong):.3f} wrong, AUC {auc:.3f}")

# BREAK 2: 80 ms frames converted as if they were 40 ms, on one long utterance.
long = utterances(1, 77, low=60, high=61)[0]
path, _ = forced_align(log_posteriors(models["plain 8x"], long), TOKENIZER.encode(long.words))
est = to_seconds(group_words(merge_spans(path), WORD_STARTS), HOP, 4)
drift = [(r[0], e[0] - r[0]) for e, r in zip(est, long.word_times)]
slope = float(np.polyfit([a for a, _ in drift], [b for _, b in drift], 1)[0])
print(f"wrong frame duration: error at {drift[0][0]:.1f} s {drift[0][1]:+.2f} s, at {drift[-1][0]:.1f} s {drift[-1][1]:+.2f} s, slope {slope:+.3f} s/s")

# BREAK 3: the same model with the blank moved to the last class, aligned with the default blank 0.
counts, good, bad = {"ValueError": 0, "aligned": 0}, [], []       # rows: |start error|, |end error|, score per frame
for u in test:
    lp = np.roll(log_posteriors(models[name], u), -1, axis=1)      # ids move down by one, blank becomes the last class
    ids = [c - 1 for c in TOKENIZER.encode(u.words)]
    starts = {c - 1 for c in WORD_STARTS}
    for blank, out in ((lp.shape[1] - 1, good), (0, bad)):
        try:
            path, score = forced_align(lp, ids, blank=blank)
        except ValueError:
            counts["ValueError"] += 1
            continue
        counts["aligned"] += blank == 0
        est = to_seconds(group_words(merge_spans(path, blank), starts), HOP, k)
        out.append(np.mean([(abs(e[0] - r[0]), abs(e[1] - r[1]), score / len(lp)) for e, r in zip(est, u.word_times)], axis=0))
good, bad = np.mean(good, axis=0), np.mean(bad, axis=0)
print(f"blank mismatch: {counts}; start / end MAE {1000 * good[0]:.0f} / {1000 * good[1]:.0f} ms with the right blank, "
      f"{1000 * bad[0]:.0f} / {1000 * bad[1]:.0f} ms with blank 0; log-score per frame {good[2]:.2f} against {bad[2]:.2f}")
print("wrote", labkit.write_run(LAB, "timestamps", rows, {
    "question": "How biased are spike and span-edge word times, and does a fixed offset repair them?",
    "workload": {"configuration": f"dev 60, test {N} synthetic utterances, noise 0.5 (clean) and 0.9 (noisy), tolerance {TOLERANCE} s"},
    "aggregated_metrics": {"table": table, "peakiness": peaky,
                           "wrong_transcript": {"aligned": len(wrong), "auc_score_per_frame": auc, "median_abs_start_error": float(np.median(one_wrong)),
                                                "median_abs_start_error_right_transcript": float(np.median(one_right))},
                           "wrong_frame_duration_slope": slope, "blank_mismatch": {**counts, "start_end_mae_score_right": good.tolist(), "start_end_mae_score_wrong": bad.tolist()}},
    "confidence": {"method": "bootstrap over utterances", "confidence_level": 0.95, "intervals": "median_ci95 fields"},
    "known_limitations": ["toy models and features; bias size and sign depend on them", "one training seed per model",
                          "spikes are scored only where the greedy text is right"]}))
