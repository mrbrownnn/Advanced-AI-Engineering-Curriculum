"""Print the blinded annotation sheet: prompts, dates, evidence and claims, no labels.

    python fixtures/print_sheet.py                   # read it
    python fixtures/print_sheet.py --template        # JSON template for my_labels.json
"""
import json
import pathlib
import sys

corpus = json.loads((pathlib.Path(__file__).parent / "corpus.json").read_text(encoding="utf-8"))
if "--template" in sys.argv:
    print(json.dumps({c["id"]: "" for r in corpus["responses"] for c in r["claims"]}, indent=1))
    sys.exit()
print("EVIDENCE (higher authority wins)")
for e in corpus["evidence"]:
    print(f"  {e['id']:>4}  {e['entity']} | {e['attribute']} = {e['value']} | "
          f"valid {e['valid_from']} to {e['valid_to'] or 'now'} | authority {e['authority']}")
for r in corpus["responses"]:
    print(f"\n{r['id']}  as of {r['as_of']}  family={r['family']}  citations required={r['citations_required']}")
    print(f"  prompt:  {r['prompt']}\n  output:  {r['text']}")
    print(f"  required facts: {', '.join(' / '.join(x) for x in r['required']) or 'none'}")
    for c in r["claims"]:
        print(f"    {c['id']}  {c['entity']} | {c['attribute']} = {c['value']}  cites {c['cites'] or '-'}")
