"""Lab E: replay synthetic requests through four length rules and compare with natural length.

"Natural" is an assumed duration model (speech_world.Assumptions). No audio is generated.

    python experiments/run_replay.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.append(str(LAB / "starter"))   # speech_world.py is provided in starter/ only
import labkit  # noqa: E402

labkit.use_impl(LAB)
from length_rule import byte_rule, frames, slice_name, syllable_rule  # noqa: E402
from speech_world import FRAME_RATE, SHORT, Assumptions, make_text, natural_seconds  # noqa: E402

N = 60
CASES = [("en", "en", "short"), ("zh", "zh", "short"), ("en", "zh", "short"), ("zh", "en", "short"),
         ("en", "en", 4), ("en", "en", 12), ("en", "en", 40), ("zh", "zh", 12), ("zh", "zh", 40),
         ("en", "zh", 12), ("en", "zh", 40), ("zh", "en", 12), ("zh", "en", 40)]
NOMINAL = {"en": 0.19, "zh": 0.21}      # what the fix believes; the world may differ


def requests(ref_lang, gen_lang, size, world, rng, transcript="right"):
    for _ in range(N):
        tempo = float(np.exp(rng.normal(0, 0.12)))
        ref_text, ref_syl = make_text(ref_lang, 24, rng)
        ref_seconds = natural_seconds(ref_syl, ref_lang, tempo, world, rng)
        if size == "short":
            text = str(rng.choice(list(SHORT[gen_lang])))
            syl = SHORT[gen_lang][text]
        else:
            text, syl = make_text(gen_lang, size, rng)
        if transcript == "second half missing":
            ref_text = ref_text[:len(ref_text) // 2]
        if transcript == "extra sentence":
            ref_text += " " + make_text(ref_lang, 12, rng)[0]
        yield ref_seconds, ref_text, text, syl, natural_seconds(syl, gen_lang, tempo, world)


def ratios(case, world, rng, transcript="right"):
    ref_lang, gen_lang, size = case
    rows = []
    for ref_s, ref_text, text, syl, natural in requests(*case, world, rng, transcript):
        fr = frames(ref_s)
        pinned = byte_rule(fr, ref_text, text)
        got = {"pinned": pinned.generated, "no override": byte_rule(fr, ref_text, text, short_override=False).generated,
               "syllable": syllable_rule(ref_s, ref_text, text, ref_lang, gen_lang, NOMINAL)}
        want = natural * FRAME_RATE
        rows.append({"slice": slice_name(pinned.gen_bytes, ref_lang, gen_lang), "case": f"{ref_lang}->{gen_lang} {size}",
                     "transcript": transcript, "gen_bytes": pinned.gen_bytes, "natural_frames": want, **got,
                     "silence_if_normal_rate_s": max(0.0, (pinned.generated - want) / FRAME_RATE),
                     "syllables_per_s_if_stretched": syl / (pinned.generated / FRAME_RATE)})
    return rows


RULES = ("pinned", "no override", "syllable")
median = lambda rows, rule: float(np.median([r[rule] / r["natural_frames"] for r in rows]))
spread = lambda rows, rule: float(np.mean([abs(np.log2(r[rule] / r["natural_frames"])) for r in rows]))
rng, world, rows, table = np.random.default_rng(0), Assumptions(), [], {}
print("median generated / natural length      pinned  no override  syllable | pinned: extra silence s  or syllables/s")
for case in CASES:
    cell = ratios(case, world, rng)
    rows += cell
    table[cell[0]["case"]] = {r: median(cell, r) for r in RULES}
    print(f"{cell[0]['slice']:16s} {cell[0]['case']:16s} " + "  ".join(f"{median(cell, r):9.2f}" for r in RULES) +
          f"  | {np.median([r['silence_if_normal_rate_s'] for r in cell]):8.2f}"
          f"  {np.median([r['syllables_per_s_if_stretched'] for r in cell]):8.2f}")
slices = {s: {r: spread([x for x in rows if x["slice"] == s], r) for r in RULES}
          for s in ("under 10 bytes", "cross-script", "same script")}
print("\nmean |log2(generated / natural)| by slice (0 is perfect, 1 is a factor of two)")
for s, v in slices.items():
    print(f"  {s:16s}" + "  ".join(f"{r} {x:.2f}" for r, x in v.items()))
print("\nwrong prompt transcript, en->en 12, median ratio")
for t in ("right", "second half missing", "extra sentence"):
    cell = ratios(("en", "en", 12), world, rng, t)
    rows += cell
    table[f"transcript: {t}"] = {r: median(cell, r) for r in RULES}
    print(f"  {t:22s}" + "  ".join(f"{r} {median(cell, r):.2f}" for r in RULES))
print("\nsensitivity: assumed Chinese seconds per syllable; median ratio en->zh 40 / zh->en 40")
sensitivity = {}
for sec in (0.15, 0.21, 0.27):
    w = Assumptions(seconds_per_syllable_zh=sec)
    pair = [ratios((a, b, 40), w, rng) for a, b in (("en", "zh"), ("zh", "en"))]
    sensitivity[sec] = {r: [median(c, r) for c in pair] for r in RULES}
    print(f"  {sec:.2f} s: " + "   ".join(f"{r} {median(pair[0], r):.2f} / {median(pair[1], r):.2f}" for r in RULES))
path = labkit.write_run(LAB, "replay", rows, {
    "question": "Where does the byte-ratio rule miss natural length, and does a syllable rule repair it?",
    "workload": {"configuration": f"{N} synthetic requests per case, assumptions {world}"},
    "aggregated_metrics": {"cases": table, "slices": slices, "zh_seconds_sensitivity": sensitivity},
    "known_limitations": ["natural length is an assumed model", "no audio: silence and rate are the two extreme readings",
                          "prompt leakage and word error rate need a real model"]})
print(f"wrote {len(rows)} rows to {path}")
