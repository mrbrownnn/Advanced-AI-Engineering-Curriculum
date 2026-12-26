"""Lab A experiment. Two parts:

1. The hand-written corpus: response-level, claim-level and severity metrics, rater
   agreement, and the automatic judge. Uses my_labels.json when you have made one.
2. A synthetic sweep over claims per response and failure concentration. It shows
   where the hypothesis fails.

    python experiments/run_taxonomy.py
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402
import make_corpus  # noqa: E402

labkit.use_impl(LAB)
import taxonomy as tx  # noqa: E402


def score_all(responses, evidence, aliases, labels=None):
    by_entity = {}
    for e in evidence:
        by_entity.setdefault(e["entity"], []).append(e)
    out = []
    for r in responses:
        ev = [e for c in r["claims"] for e in by_entity.get(c["entity"], [])]
        lab = {c["id"]: labels[c["id"]] if labels else tx.label_claim(c, ev, r["as_of"], aliases) for c in r["claims"]}
        cit = {c["id"]: tx.citation_status(c, evidence if labels else ev, aliases) for c in r["claims"]}
        out.append(tx.score_response(r, lab, cit))
    return out


def summary(scores):
    prec = [s["precision"] for s in scores if s["precision"] is not None]
    rec = [s["recall"] for s in scores if s["recall"] is not None]
    return {"n": len(scores), "response_fail_rate": round(sum(s["fail"] for s in scores) / len(scores), 3),
            "mean_precision": round(sum(prec) / len(prec), 3), "mean_recall": round(sum(rec) / len(rec), 3),
            "severity_per_response": round(sum(s["severity"] for s in scores) / len(scores), 3),
            **{k: round(v, 3) if v is not None else None for k, v in tx.hidden_by_response_label(scores).items()}}


corpus = json.loads((LAB / "fixtures/corpus.json").read_text(encoding="utf-8"))
lab = json.loads((LAB / "fixtures/labels.json").read_text(encoding="utf-8"))
gold, rows = lab["adjudicated"], []

scores = score_all(corpus["responses"], corpus["evidence"], corpus["aliases"], gold)
print("hand-written corpus, adjudicated labels")
for r, s in zip(corpus["responses"], scores):
    rows.append({"part": "corpus", "id": r["id"], "family": r["family"], **s})
    print(f"  {r['id']} {r['family']:9} fail={s['fail']!s:5} precision={s['precision']} recall={s['recall']} causes={s['causes']}")
corpus_summary = summary(scores)
print(" ", corpus_summary)

ids = sorted(gold)
raters = {"rater_a": lab["rater_a"], "rater_b": lab["rater_b"], "auto_judge": lab["auto_judge"]}
mine = LAB / "my_labels.json"
if mine.exists():
    raters["mine"] = json.loads(mine.read_text(encoding="utf-8"))
kappas = {"a_vs_b": tx.cohen_kappa([lab["rater_a"][i] for i in ids], [lab["rater_b"][i] for i in ids])}
for name, r in raters.items():
    kappas[f"{name}_vs_adjudicated"] = tx.cohen_kappa([r[i] for i in ids], [gold[i] for i in ids])
kappas = {k: round(v, 3) for k, v in kappas.items()}
judge = tx.evaluator_errors(lab["auto_judge"], gold)
print("kappa", kappas, "\nautomatic judge", judge)

print("sweep: 2000 synthetic responses per cell, claim failure probability 0.2")
sweep = []
for n_claims in (1, 3, 8):
    for conc in (0.0, 0.5, 1.0):
        resp, ev = make_corpus.make(2000, n_claims, 0.2, conc, seed=71)
        sweep.append({"claims_per_response": n_claims, "concentration": conc, **summary(score_all(resp, ev, {}))})
        print(" ", sweep[-1])
print("two prompt families")
families = []
for name, n_claims, p in (("short", 2, 0.20), ("long", 8, 0.10)):
    resp, ev = make_corpus.make(2000, n_claims, p, 0.5, seed=72)
    families.append({"family": name, "claims_per_response": n_claims, "p_fail": p, **summary(score_all(resp, ev, {}))})
    print(" ", families[-1])
rows += [{"part": "sweep", **s} for s in sweep] + [{"part": "families", **f} for f in families]

path = labkit.write_run(LAB, "taxonomy", rows, {
    "question": "What does one pass/fail label per response hide, and when does it hide nothing?",
    "workload": {"configuration": "13 hand-written outputs; synthetic sweep, seeds 71 and 72"},
    "aggregated_metrics": {"corpus": corpus_summary, "kappa": kappas, "judge": judge, "sweep": sweep, "families": families},
    "known_limitations": ["synthetic text and labels, not outputs of a real model", "concentration is an assumption"],
})
print(f"wrote {len(rows)} rows to {path}")
