"""Lab B experiment 2: is the speaker interval wider, and is it the honest one? SIMULATED counts.

Many test sets are drawn from a population with a known WER. Coverage is the fraction of 95%
intervals that contain it. This takes a few seconds.

    python experiments/run_intervals.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bootstrap import difference_interval, wer_interval, weights  # noqa: E402
from population import Population, sample, true_wer_a  # noqa: E402

SETS, B = 200, 400
rows, cells = [], {}
for sd in (0.0, 0.3, 0.8):
    pop = Population(speaker_sd=sd)
    truth = true_wer_a(pop)
    for speakers, per in ((8, 20), (40, 4), (40, 20)):
        r = []
        for k in range(SETS):
            d = sample(pop, speakers, per, seed=(7, k))
            wu, ws, wi = (weights(g, B, s).astype(float) for g, s in (       # float: a much faster product
                (np.arange(len(d.words)), k), (d.speaker, k), (d.speaker, SETS + k)))
            _, ulo, uhi = wer_interval(d.errors_a, d.words, wu)
            _, slo, shi = wer_interval(d.errors_a, d.words, ws)
            _, plo, phi = difference_interval(d.errors_a, d.errors_b, d.words, ws, ws)
            _, ilo, ihi = difference_interval(d.errors_a, d.errors_b, d.words, ws, wi)
            r.append({"speaker_sd": sd, "speakers": speakers, "per_speaker": per, "set": k,
                      "utt_width": uhi - ulo, "spk_width": shi - slo, "utt_covers": bool(ulo <= truth <= uhi),
                      "spk_covers": bool(slo <= truth <= shi), "paired_width": phi - plo, "unpaired_width": ihi - ilo,
                      "paired_detects": bool(phi < 0), "unpaired_detects": bool(ihi < 0)})
        rows += r

        def avg(key):
            return float(np.mean([x[key] for x in r]))
        c = {"true_wer": truth, "width_ratio_speaker_over_utterance": avg("spk_width") / avg("utt_width"),
             "sets_where_speaker_is_wider": float(np.mean([x["spk_width"] > x["utt_width"] for x in r])),
             "coverage_utterance": avg("utt_covers"), "coverage_speaker": avg("spk_covers"),
             "width_ratio_unpaired_over_paired": avg("unpaired_width") / avg("paired_width"),
             "detects_paired": avg("paired_detects"), "detects_unpaired": avg("unpaired_detects")}
        cells[f"speaker_sd {sd} / {speakers} speakers x ~{per}"] = c
        print(f"sd {sd}  {speakers:2d} x ~{per:2d}: speaker/utterance width {c['width_ratio_speaker_over_utterance']:.2f} "
              f"(wider in {c['sets_where_speaker_is_wider']:.0%})  coverage utt {c['coverage_utterance']:.3f} "
              f"spk {c['coverage_speaker']:.3f} | unpaired/paired width {c['width_ratio_unpaired_over_paired']:.2f}  "
              f"finds B<A: paired {c['detects_paired']:.2f} unpaired {c['detects_unpaired']:.2f}")
path = labkit.write_run(LAB, "intervals", rows, {
    "question": "When speakers repeat, is the speaker bootstrap wider, and which interval covers the true WER?",
    "workload": {"configuration": f"{SETS} simulated test sets per cell, {B} replicates; B has 0.9 x the error rate of A"},
    "aggregated_metrics": cells,
    "confidence": {"method": "coverage has a standard error of about 0.015 at 0.95 with 200 sets",
                   "confidence_level": None, "intervals": {}},
    "known_limitations": ["simulated error counts", "log-normal speaker effects are an assumption"]})
print(f"wrote {len(rows)} rows to {path}")
