"""Lab A experiment 2: strings that break the number: p m / o k, Hindi, and silent clips.

    python experiments/run_break.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from corpus import hindi_pairs, make_corpus, no_speech_pairs, transcribe  # noqa: E402
from harness import score, tokens, wer  # noqa: E402
from normalizers import NORMALIZERS  # noqa: E402

DEFAULT, _, WHISPER = NORMALIZERS
rows, summary = [], {}

print("1. strings: normalized reference | normalized hypothesis | WER")
for ref, hyp in [("it's 5 pm.", "it is five p m"), ("it's 5 pm.", "it is five pm"), ("o k", "OK"),
                 ("um I paid $20 [noise]", "I paid twenty dollars"), ("pay five dollars", "pay 5 dollars")]:
    r = {"part": "strings", "ref": ref, "hyp": hyp}
    for n in (DEFAULT, WHISPER):
        r[n.name] = wer(score([(ref, hyp)], n).total)
    print(f"   {WHISPER.fn(ref)} | {WHISPER.fn(hyp)} | default {r['default']:.2f}, whisper_style {r['whisper_style']:.2f}")
    rows.append(r)

print("2. Hindi word lists; every error is a wrong or added vowel sign")
pairs = hindi_pairs(200, near_rate=0.3, seed=4)
for norm, unit, spaces in ((DEFAULT, "word", True), (WHISPER, "word", True), (DEFAULT, "char", True), (DEFAULT, "char", False)):
    rep = score(pairs, norm, unit, spaces)
    before = sum(len(tokens(r)) for r, _ in pairs)
    after = sum(len(tokens(norm.fn(r))) for r, _ in pairs)
    hidden = sum(r != h and WHISPER.fn(r) == WHISPER.fn(h) for r, h in pairs) if norm is WHISPER else 0
    r = {"part": "hindi", "normalizer": norm.name, "unit": unit, "keep_spaces": spaces, "rate": wer(rep.total),
         "ref_words_before": before, "ref_words_after": after, "wrong_lines_scored_perfect": hidden}
    print(f"   {norm.name:13s} {unit} spaces={spaces}: rate {r['rate']:.3f}; reference words {before} -> {after}; "
          f"wrong lines scored as perfect: {hidden}")
    rows.append(r)

print("3. silent clips: 200 speech clips plus 40 without speech")
utts = make_corpus(200, 0.25, seed=5)
speech = list(zip([u.reference for u in utts], transcribe(utts, "large", "verbatim", seed=6)))
for rate in (0.0, 0.5, 1.0):
    silent = no_speech_pairs(40, rate, seed=7)
    rep = score(speech + silent, WHISPER)
    pooled = (rep.total.errors + rep.empty_insertions) / rep.total.ref_len
    alone = score(silent, WHISPER)
    r = {"part": "silence", "hallucination_rate": rate, "wer_speech_only": wer(rep.total), "n_empty": rep.n_empty,
         "empty_insertions": rep.empty_insertions, "wer_if_insertions_are_pooled": pooled,
         "jiwer_rule_on_silent_slice": alone.empty_insertions}
    print(f"   hallucination rate {rate}: WER {wer(rep.total):.3f} on speech; {rep.n_empty} empty references, "
          f"{rep.empty_insertions} inserted words; pooled together {pooled:.3f}; "
          f"jiwer's N=0 rule on the silent slice returns {alone.empty_insertions}")
    rows.append(r)
path = labkit.write_run(LAB, "break", rows, {
    "question": "Which strings, scripts and clips make a normalized WER misleading?",
    "workload": {"configuration": "fixed strings; 200 synthetic Hindi word lists; 200 speech and 40 silent simulated clips"},
    "aggregated_metrics": {"rows": rows},
    "known_limitations": ["simulated errors; Hindi lines are word lists, not sentences"]})
print(f"wrote {len(rows)} rows to {path}")
