"""Lab B experiment 1: do the paper's rule and the port agree? Exact probabilities on replayed states.

    python experiments/run_rules.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from decode import generate  # noqa: E402
from sampling import Sampler, escape, fires, nucleus, window  # noqa: E402
from toy_tts import EOS, Session, make_sentence  # noqa: E402

COPY, SENTENCES = 0.3, 12
rows = []
for kind in ("normal", "long", "repetitive"):
    for seed in range(SENTENCES):
        x, other = make_sentence(kind, seed), make_sentence("normal", 1000 + seed)
        prompt = generate(Session(other, COPY), EOS, other.text_tokens, Sampler(), seed).codes[-75:]
        codes = generate(Session(x, COPY), EOS, x.text_tokens, Sampler(), seed).codes
        session = Session(x, COPY)
        # Teacher forcing: both rules see the same states, so any difference comes from the rule.
        for step, code in enumerate(codes):
            p = session.probs()
            q = nucleus(p, 0.8, 25)
            for tau in (0.1, 0.15):
                row = {"kind": kind, "seed": seed, "step": step, "tau": tau}
                for label, rule, history in (("port", "code", window(prompt, codes[:step], "code")),
                                             ("paper", "paper", window(prompt, codes[:step], "paper")),
                                             ("paper, no prompt", "paper", codes[:step])):
                    hit = [int(c) for c in np.flatnonzero(q) if fires(int(c), history, 10, tau, rule)]
                    row[f"{label}: trigger"] = float(q[hit].sum())
                    row[f"{label}: repeat"] = float(sum(q[c] * escape(p, c, rule)[c] for c in hit))
                rows.append(row)
            session.push(code)

summary = {}
for tau in (0.1, 0.15):
    for phase, keep in (("steps 0-9", lambda r: r["step"] < 10), ("later steps", lambda r: r["step"] >= 10)):
        part = [r for r in rows if r["tau"] == tau and keep(r)]
        for label in ("port", "paper", "paper, no prompt"):
            t = np.mean([r[f"{label}: trigger"] for r in part])
            again = np.mean([r[f"{label}: repeat"] for r in part]) / t
            mismatch = np.mean([abs(r[f"{label}: trigger"] - r["port: trigger"]) > 1e-12 for r in part])
            summary[f"tau {tau} / {phase} / {label}"] = {"trigger_probability": float(t),
                                                         "repeat_given_trigger": float(again),
                                                         "steps_that_differ_from_port": float(mismatch)}
for key, s in summary.items():
    print(f"{key:42s} trigger {s['trigger_probability']:.3f}  same code again after a trigger "
          f"{s['repeat_given_trigger']:.3f}  steps differing from port {s['steps_that_differ_from_port']:.1%}")
path = labkit.write_run(LAB, "rules", rows, {
    "question": "Do paper RAS and the port trigger identically, and what happens after a trigger?",
    "workload": {"configuration": f"toy codec LM, copy={COPY}, {SENTENCES} sentences per class, teacher-forced"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy token stream; trigger rates are not those of a real speech LM",
                          "states come from the port's own generations"]})
print(f"wrote {len(rows)} rows to {path}")
