"""Lab A: audit 200 synthetic sentences under several front-end settings.

The strings are produced by real code on synthetic text. The "heard" words are SIMULATED.

    python experiments/run_audit.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.append(str(LAB / "starter"))   # frontend.py is provided in starter/ only
import labkit  # noqa: E402

labkit.use_impl(LAB)
import frontend as fe  # noqa: E402
from audit import (STAGES, drift, encode, first_fault, front_end_share, intersperse,  # noqa: E402
                   inventory_report, rates_by_category)

CORPUS = fe.make_corpus(200, seed=0)
TRAIN = [fe.phonemize(i.spoken) for i in fe.make_corpus(400, seed=99)]   # release 1.0, ASCII step, punctuation kept
INVENTORY = {s: k + 1 for k, s in enumerate(sorted({s for row in TRAIN for s in row}))}
BASE = dict(normalizer="rules", version="1.0", ascii_step=True, keep_punctuation=True)
CONFIGS = {"baseline": {}, "assisted normalizer": dict(normalizer="assisted"),
           "release 1.1": dict(version="1.1"), "no ASCII step": dict(ascii_step=False),
           "punctuation stripped": dict(keep_punctuation=False),
           "assisted + release 1.1": dict(normalizer="assisted", version="1.1")}
ACOUSTIC = (0.001, 0.005, 0.02, 0.05, 0.1)      # assumed per-word error rates of the model and transcriber

rows, summary, share = [], {}, {}
for name, change in CONFIGS.items():
    cfg = {**BASE, **change}
    phon = {k: cfg[k] for k in ("version", "ascii_step", "keep_punctuation")}
    for p in ACOUSTIC:
        records, strings = [], []
        for k, item in enumerate(CORPUS):
            text = fe.NORMALIZERS[cfg["normalizer"]](item, seed=k)
            symbols = fe.phonemize(text, **phon)
            ids, unknown = encode(symbols, INVENTORY)
            heard = fe.simulated_listener(item, text, symbols, unknown, p, seed=k)
            want = fe.words_of(item.spoken)
            fault = first_fault(want, fe.words_of(text), fe.intended_symbols(item), symbols, unknown, heard)
            strings.append(symbols)
            records.append({"config": name, "acoustic_error": p, "category": item.category, "raw": item.raw,
                            "normalized": text, "symbols": "".join(symbols), "L": len(symbols),
                            "L_with_blanks": len(intersperse(ids)), "unknown": len(unknown), "fault": fault,
                            "heard_wrong": heard != want})
        share.setdefault(name, {})[str(p)] = front_end_share(records)
        if p == 0.02:
            rows += records
            rates = rates_by_category(records)
            total = {s: sum(r["fault"] == s for r in records) / len(records) for s in STAGES}
    report = inventory_report(TRAIN, strings)
    vocab = {w for i in CORPUS for w in fe.words_of(fe.to_ascii(i.spoken))}
    changed = drift({w: fe.g2p_word(w, "1.0") for w in vocab}, {w: fe.g2p_word(w, cfg["version"]) for w in vocab})
    summary[name] = {"rates_by_category": rates, "inventory": report, "drifted_words": len(changed),
                     "vocabulary": len(vocab)}
    print(f"\n{name}: share of sentences by first fault, 2% acoustic error: " +
          ", ".join(f"{s} {v:.3f}" for s, v in total.items()))
    print(f"  unknown symbols {report['unknown']}; vanished {report['vanished']}; "
          f"drifted words {len(changed)}/{len(vocab)}")
    print("  front-end share of heard-wrong sentences: " +
          ", ".join(f"p={p}: {'none' if v is None else format(v, '.2f')}" for p, v in share[name].items()))
print("\nbaseline, per category:")
for c, r in summary["baseline"]["rates_by_category"].items():
    print(f"  {c:13s}" + "  ".join(f"{s} {v:.2f}" for s, v in r.items()))
path = labkit.write_run(LAB, "audit", rows, {
    "question": "Which share of content errors is already visible before any audio exists?",
    "workload": {"configuration": "200 synthetic sentences, ten equal categories, toy front-end"},
    "aggregated_metrics": {"configs": summary, "front_end_share_by_acoustic_error": share},
    "known_limitations": ["the category mix and acoustic error rates are assumptions",
                          "heard words are simulated; no synthesis and no ASR", "toy phonemizer, not eSpeak"]})
print(f"wrote {len(rows)} rows to {path}")
