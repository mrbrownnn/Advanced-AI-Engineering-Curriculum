"""Lab A experiment 1: does the normalizer move WER more than one step in model size?

Transcripts are SIMULATED (corpus.py). A result here is about those assumptions.

    python experiments/run_sensitivity.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from corpus import SIZES, make_corpus, transcribe  # noqa: E402
from harness import mer, paired_interval, score, wer  # noqa: E402
from normalizers import NORMALIZERS  # noqa: E402

N, SHARES, STEPS = 300, (0.0, 0.25, 1.0), (("small", "medium"), ("medium", "large"))
rows, cells = [], {}
for style in ("verbatim", "written"):
    for share in SHARES:
        utts = make_corpus(N, share, seed=1)
        refs = [u.reference for u in utts]
        rep = {(size, n.name): score(zip(refs, transcribe(utts, size, style, seed=2)), n)
               for size in SIZES for n in NORMALIZERS}
        for (size, norm), r in rep.items():
            t = r.total
            rows.append({"style": style, "format_share": share, "size": size, "normalizer": norm,
                         "version": r.version, "H": t.hits, "S": t.subs, "D": t.dels, "I": t.ins,
                         "wer": wer(t), "mer": mer(t), "n_empty": r.n_empty})
        print(f"\nstyle={style} format_share={share}: pooled WER")
        for size in SIZES:
            print(f"  {size:7s}" + "".join(f"  {n.name} {wer(rep[size, n.name].total):.3f}" for n in NORMALIZERS))
        for a, b in STEPS:
            for old, new in zip(NORMALIZERS, NORMALIZERS[1:]):
                move = wer(rep[a, new.name].total) - wer(rep[a, old.name].total)
                point, lo, hi = paired_interval(rep[a, new.name], rep[b, new.name])
                bigger = abs(move) > max(abs(lo), abs(hi))
                key = f"{style} / share {share} / {old.name}->{new.name} vs {a}->{b}"
                cells[key] = {"normalizer_move": move, "model_step": point, "model_ci95": [lo, hi],
                              "move_exceeds_interval": bool(bigger)}
                print(f"  {old.name:11s}-> {new.name:13s} moves {a} by {move:+.3f};  {a}->{b} "
                      f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]  exceeds: {bigger}")
wins = sum(c["move_exceeds_interval"] for c in cells.values())
print(f"\nthe normalizer move is outside the model-size interval in {wins} of {len(cells)} cells")
path = labkit.write_run(LAB, "sensitivity", rows, {
    "question": "Is the WER change from a normalizer larger than the paired interval of one model-size step?",
    "workload": {"configuration": f"{N} simulated utterances per cell; assumed segment error rates {SIZES}"},
    "aggregated_metrics": cells,
    "confidence": {"method": "paired percentile bootstrap over utterances", "confidence_level": 0.95,
                   "intervals": "inside aggregated_metrics"},
    "known_limitations": ["simulated recognisers, not Whisper checkpoints",
                          "whisper_style is a re-implementation checked on 16 recorded rows"]})
print(f"wrote {len(rows)} rows to {path}")
