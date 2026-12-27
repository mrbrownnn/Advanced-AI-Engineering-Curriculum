"""Lab C experiment 1: the same name, two units. Compression ratios of real strings, no decoder.

Word ids come from the toy vocabulary (one id per word). A real BPE tokenizer gives other ids.

    python experiments/run_ratios.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-b-seek-guard-telemetry")
import numpy as np  # noqa: E402
from guards import compression_ratio  # noqa: E402
from ratios import matched_threshold, token_byte_ratio  # noqa: E402
from runtimes import VOCAB_SIZE  # noqa: E402
from toy_longform import PHRASES, VOCAB, WORD_ID  # noqa: E402

rng = np.random.default_rng(0)


def strings(split_seed, phrases):
    """(kind, words): loops of a phrase, and ordinary text of random words."""
    r = np.random.default_rng(split_seed)
    out = [("loop", p, n, p.split() * n) for p in phrases for n in range(1, 41)]
    return out + [("ordinary", "", n, [VOCAB[i] for i in r.integers(0, len(VOCAB), n)])
                  for n in r.integers(5, 90, 200)]


def measure(items):
    return [{"kind": k, "phrase": p, "repeats_or_words": int(n), "text": compression_ratio(" ".join(w)),
             "tokens": token_byte_ratio([WORD_ID[x] for x in w], VOCAB_SIZE)} for k, p, n, w in items]


# Match the threshold on random word pairs and triples, then test it on the toy's own phrases.
pairs = [" ".join(rng.choice(VOCAB, k, replace=False)) for k in (1, 1, 2, 2, 3, 3)]
fit, test = measure(strings(1, pairs)), measure(strings(2, PHRASES))
matched = matched_threshold([r["text"] for r in fit], [r["tokens"] for r in fit], 2.4)
summary = {"matched_token_threshold": matched}
for p in PHRASES:
    mine = [r for r in test if r["phrase"] == p]
    cross = {f"{unit} > {t:.2f}": next((r["repeats_or_words"] for r in mine if r[unit] > t), None)
             for unit, t in (("text", 2.4), ("tokens", 2.4), ("tokens", 1.35), ("tokens", matched))}
    summary[p] = cross
    print(f"first repeat count that fires, {p!r}: {cross}")
for t in (2.4, 1.35, matched):
    wrong = [r for r in test if (r["text"] > 2.4) != (r["tokens"] > t)]
    false = sum(r["kind"] == "ordinary" and r["tokens"] > t for r in test)
    summary[f"token threshold {t:.2f}"] = {"disagreements_with_text_2.4": len(wrong), "ordinary_flagged": false}
    print(f"token threshold {t:.2f}: {len(wrong)}/{len(test)} decisions differ from text > 2.4; "
          f"ordinary strings flagged {false}/200")
print("largest ratio of an ordinary string: text "
      f"{max(r['text'] for r in test if r['kind'] == 'ordinary'):.2f}, tokens "
      f"{max(r['tokens'] for r in test if r['kind'] == 'ordinary'):.2f}")
path = labkit.write_run(LAB, "ratios", fit + test, {
    "question": "Does one threshold mean the same on text bytes and on token bytes?",
    "workload": {"configuration": "loops of 1-40 repeats and 200 random word strings; fit and test phrases differ"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy vocabulary with one id per word; repeat with the real tokenizer"]})
print(f"wrote {len(fit + test)} rows to {path}")
