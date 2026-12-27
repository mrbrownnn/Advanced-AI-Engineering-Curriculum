"""Lab D experiment 1: does the ranking of two TTS systems survive a change of instrument?

The prompt noise is swept, because system Q copies it. Synthetic voices, toy embedders, SIMULATED ASR.

    python experiments/run_panel.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB, "lab-a-wer-harness")
from transcribers import ASR, make_texts, transcribe  # noqa: E402
from tts_metrics import (asr_errors, changed_swaps, number_cleanup, paired_difference, seed_cleanup,  # noqa: E402
                         sim_scores, verdict)
from voices import Embedder, resynthesize, speak, speakers, synthesize  # noqa: E402

VOICES, TEXTS, NOISE = 80, 400, (0.0, 0.1, 0.3)
EMBEDDERS = [Embedder("clean"), Embedder("robust")]
voices, texts = speakers(VOICES, 77), make_texts(TEXTS)
rows, summary = [], {}
for noise in NOISE:
    raw = [speak(v, noise, (20, i)) for i, v in enumerate(voices)]
    prompts = {"raw prompt": raw, "resynthesized": [resynthesize(x) for x in raw]}
    out = {s: [synthesize(s, v, noise, (21, ord(s), i)) for i, v in enumerate(voices)] for s in "PQ"}
    again = [speak(v, noise, (22, i)) for i, v in enumerate(voices)]        # same voice, natural: the ceiling
    print(f"\nprompt noise {noise}")
    sim_v, wer_v, sim_points, wer_points = {}, {}, {}, {}      # verdicts from intervals and from bare means
    for e in EMBEDDERS:
        for kind, ref in prompts.items():
            s = {k: sim_scores(e, ref, x) for k, x in (*out.items(), ("ceiling", again))}
            d = paired_difference(s["P"], s["Q"])
            sim_v[e.name, kind] = verdict(d, higher_is_better=True)
            sim_points[e.name, kind] = verdict((d[0],) * 3, higher_is_better=True)
            rows.append({"noise": noise, "metric": "SIM", "instrument": [e.name, kind], "n": VOICES,
                         "P": float(s["P"].mean()), "Q": float(s["Q"].mean()), "ceiling": float(s["ceiling"].mean()),
                         "difference": d, "verdict": sim_v[e.name, kind]})
            print(f"  SIM  {e.name:6s} {kind:14s} P {s['P'].mean():.3f}  Q {s['Q'].mean():.3f}  ceiling "
                  f"{s['ceiling'].mean():.3f}  Q-P {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]  better: {sim_v[e.name, kind]}")
    for asr in ASR:
        for cname, cleanup in (("seed", seed_cleanup), ("numbers", number_cleanup)):
            e = {s: asr_errors(texts, transcribe(texts, s, asr, noise if s == "Q" else 0.0, 5), cleanup) for s in "PQ"}
            pooled = {s: float(x.sum() / n.sum()) for s, (x, n) in e.items()}
            mean = {s: float((x / n).mean()) for s, (x, n) in e.items()}
            d = paired_difference(e["P"][0], e["Q"][0])                    # errors per utterance; same references
            wer_v[asr, cname] = verdict(d, higher_is_better=False)
            wer_points[asr, cname] = verdict((d[0],) * 3, higher_is_better=False)
            rows.append({"noise": noise, "metric": "ASR-WER", "instrument": [asr, cname], "n": TEXTS, "P": pooled["P"],
                         "Q": pooled["Q"], "mean_P": mean["P"], "mean_Q": mean["Q"], "difference": d,
                         "verdict": wer_v[asr, cname]})
            print(f"  WER  {asr:6s} {cname:14s} P {pooled['P']:.3f}  Q {pooled['Q']:.3f}  (utterance mean {mean['P']:.3f}, "
                  f"{mean['Q']:.3f})  errors Q-P {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]  better: {wer_v[asr, cname]}")
    flips = {"SIM, bare means": changed_swaps(sim_points), "SIM, intervals": changed_swaps(sim_v),
             "ASR-WER, bare means": changed_swaps(wer_points), "ASR-WER, intervals": changed_swaps(wer_v)}
    summary[f"noise {noise}"] = {k: [[list(a), list(b)] for a, b in v] for k, v in flips.items()}
    print("  swaps that reverse a ranking: " + "; ".join(f"{k} {len(v)} of 4" for k, v in flips.items()))
path = labkit.write_run(LAB, "panel", rows, {
    "question": "Does a change of embedder, prompt, ASR model or cleanup reverse the ranking of two TTS systems?",
    "workload": {"configuration": f"{VOICES} synthetic voices, {TEXTS} texts, prompt noise {NOISE}"},
    "aggregated_metrics": {"reversing_swaps": summary, "rows": rows},
    "confidence": {"method": "paired Student-t interval", "confidence_level": 0.95, "intervals": "inside rows"},
    "known_limitations": ["toy embedders on synthetic vowels, not WavLM or ECAPA",
                          "the ASR error rates are assumptions, so the WER verdicts follow from them"]})
print(f"wrote {len(rows)} rows to {path}")
